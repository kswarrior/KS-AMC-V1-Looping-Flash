"""
Data loading utilities for KS AMC V1 Looping Flash - interfaces with Rust data engine output.
"""

import struct
import mmap
from pathlib import Path
from typing import Iterator, Tuple, Optional, List
import torch
from torch.utils.data import IterableDataset, DataLoader


class KSAMCV1Dataset(IterableDataset):
    """
    Dataset that reads sharded binary format from Rust data engine.
    
    Binary format (per shard):
    - Header (64 bytes): magic[9], version[u32], num_sequences[u64], seq_len[u32], vocab_size[u32], num_shards[u32], shard_id[u32], flags[u32], reserved[23]
    - Token data: u32[num_sequences * seq_len]
    - Mask data: u8[num_sequences * seq_len] (in separate .mask file)
    - Doc index: i32[num_sequences * seq_len] (in separate .docidx file)
    """
    
    MAGIC = b"KSLOOPMOE"
    VERSION = 1
    HEADER_SIZE = 64
    
    def __init__(
        self,
        data_dir: str,
        sequence_length: int,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        seed: int = 42,
        split: str = "train",
    ):
        self.data_dir = Path(data_dir) / split
        self.sequence_length = sequence_length
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.seed = seed
        self.split = split
        
        # Find shard files
        self.shard_files = sorted(self.data_dir.glob("shard_*.bin"))
        if not self.shard_files:
            raise ValueError(f"No shard files found in {self.data_dir}")
        
        # Validate and load metadata
        self._load_metadata()
        
        # Assign shards to this rank
        self.my_shards = self._assign_shards()
    
    def _load_metadata(self):
        """Read header from first shard to get metadata."""
        with open(self.shard_files[0], "rb") as f:
            header = f.read(self.HEADER_SIZE)
            if len(header) < self.HEADER_SIZE:
                raise ValueError(f"Invalid header in {self.shard_files[0]}")
            
            # Magic is 9 bytes
            magic = header[:9]
            if magic != self.MAGIC:
                raise ValueError(f"Invalid magic: {magic}")
            
            # struct format: I=u32, Q=u64, I=u32, I=u32, I=u32, I=u32, I=u32, H=u16, H=u16 (but we have u32 for shard_id and flags)
            # Actually: version(u32), num_sequences(u64), seq_len(u32), vocab_size(u32), num_shards(u32), shard_id(u32), flags(u32), reserved[23]
            # That's: I Q I I I I I = 4+8+4+4+4+4+4 = 32 bytes starting at offset 9
            # Total: 9 + 32 + 23 = 64
            version, num_sequences, seq_len, vocab_size, num_shards, shard_id, flags = struct.unpack(
                "<IQIIIII", header[9:41]
            )
            
            self.version = version
            self.num_sequences_per_shard = num_sequences
            self.seq_len = seq_len
            self.vocab_size = vocab_size
            self.num_shards = num_shards
            
            if seq_len != self.sequence_length:
                raise ValueError(f"Sequence length mismatch: expected {self.sequence_length}, got {seq_len}")
    
    def _assign_shards(self) -> List[Path]:
        """Assign shards to this rank."""
        shards_per_rank = len(self.shard_files) // self.world_size
        start = self.rank * shards_per_rank
        end = start + shards_per_rank if self.rank < self.world_size - 1 else len(self.shard_files)
        return self.shard_files[start:end]
    
    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        # Deterministic shuffle per epoch
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.rank)
            indices = torch.randperm(len(self.my_shards), generator=g).tolist()
            shards = [self.my_shards[i] for i in indices]
        else:
            shards = self.my_shards
        
        for shard_file in shards:
            yield from self._iter_shard(shard_file)
    
    def _iter_shard(self, shard_file: Path) -> Iterator[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        """Iterate over sequences in a shard using memory mapping."""
        mask_file = shard_file.with_name(shard_file.name.replace("shard_", "mask_"))
        docidx_file = shard_file.with_name(shard_file.name.replace("shard_", "docidx_"))
        
        with open(shard_file, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            
            # Verify header
            header = mm[:self.HEADER_SIZE]
            magic = header[:9]
            if magic != self.MAGIC:
                raise ValueError(f"Invalid magic in {shard_file}")
            
            # struct: <IQIIIII (version, num_sequences, seq_len, vocab_size, num_shards, shard_id, flags)
            _, num_sequences, seq_len, _, _, _, _ = struct.unpack(
                "<IQIIIII", header[9:41]
            )
            
            data_start = self.HEADER_SIZE
            tokens_per_seq = seq_len
            bytes_per_seq = tokens_per_seq * 4
            
            # Load mask if available
            mask_data = None
            if mask_file.exists():
                with open(mask_file, "rb") as mf:
                    mask_data = mmap.mmap(mf.fileno(), 0, access=mmap.ACCESS_READ)
            
            # Load docidx if available
            docidx_data = None
            if docidx_file.exists():
                with open(docidx_file, "rb") as df:
                    docidx_data = mmap.mmap(df.fileno(), 0, access=mmap.ACCESS_READ)
            
            for seq_idx in range(num_sequences):
                offset = data_start + seq_idx * bytes_per_seq
                token_bytes = mm[offset:offset + bytes_per_seq]
                
                # Convert to tensor (zero-copy from mmap)
                tokens = torch.frombuffer(token_bytes, dtype=torch.int32).clone()
                tokens = tokens.to(torch.long)
                
                # Create input/target (shifted by 1 for next-token prediction)
                input_ids = tokens[:-1]
                target_ids = tokens[1:]
                
                # Get mask if available
                attention_mask = None
                if mask_data is not None:
                    mask_offset = seq_idx * tokens_per_seq
                    mask_bytes = mask_data[mask_offset:mask_offset + tokens_per_seq]
                    attention_mask = torch.frombuffer(mask_bytes, dtype=torch.uint8).clone()
                    attention_mask = attention_mask[:-1]  # Align with input_ids
                
                yield input_ids, target_ids, attention_mask


def create_dataloader(
    data_dir: str,
    sequence_length: int,
    batch_size: int,
    rank: int = 0,
    world_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 4,
    split: str = "train",
    pin_memory: bool = True,
) -> DataLoader:
    """Create a DataLoader for the LoopMoE dataset."""
    dataset = LoopMoEDataset(
        data_dir=data_dir,
        sequence_length=sequence_length,
        rank=rank,
        world_size=world_size,
        shuffle=shuffle,
        split=split,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=shuffle,
        prefetch_factor=2 if num_workers > 0 else None,
    )


def get_dataset_info(data_dir: str, split: str = "train") -> dict:
    """Get metadata about a dataset."""
    data_path = Path(data_dir) / split
    shard_files = sorted(data_path.glob("shard_*.bin"))
    
    if not shard_files:
        return {"error": "No shards found"}
    
    with open(shard_files[0], "rb") as f:
        header = f.read(64)
        magic = header[:8]
        if magic != b"KSLOOPMOE":
            return {"error": "Invalid format"}
        
        version, num_sequences, seq_len, vocab_size, num_shards, shard_id, flags = struct.unpack(
            "<IQIIIHH", header[8:32]
        )
    
    total_sequences = sum(
        _get_shard_sequences(f) for f in shard_files
    )
    
    return {
        "num_shards": len(shard_files),
        "sequences_per_shard": num_sequences,
        "total_sequences": total_sequences,
        "sequence_length": seq_len,
        "vocab_size": vocab_size,
        "total_tokens": total_sequences * seq_len,
    }


def _get_shard_sequences(shard_file: Path) -> int:
    """Get number of sequences in a shard."""
    with open(shard_file, "rb") as f:
        header = f.read(64)
        _, num_sequences, _, _, _, _, _ = struct.unpack("<IQIIIHH", header[8:32])
        return num_sequences


# For compatibility with training.py
ShardedDataset = LoopMoEDataset


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        info = get_dataset_info(sys.argv[1])
        print(info)