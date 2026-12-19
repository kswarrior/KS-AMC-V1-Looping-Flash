#!/usr/bin/env python3
"""
Tokenize TinyStories parquet files into KS AMC binary shards.

Output format matches python/ks_loopmoe/data.py:
  Header (64 bytes): magic b"KSLOOPMOE" (9), version u32, num_sequences u64,
  seq_len u32, vocab_size u32, num_shards u32, shard_id u32, flags u32,
  reserved[23].
  Token data: u32[num_sequences, seq_len] per shard.
"""

import argparse
import glob
import json
import struct
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

MAGIC = b"KSLOOPMOE"
VERSION = 1
HEADER_SIZE = 64


def write_shard(path, sequences, seq_len, vocab_size, total_shards, shard_id):
    header = bytearray()
    header.extend(MAGIC)
    header.extend(struct.pack("<I", VERSION))
    header.extend(struct.pack("<Q", len(sequences)))
    header.extend(struct.pack("<I", seq_len))
    header.extend(struct.pack("<I", vocab_size))
    header.extend(struct.pack("<I", total_shards))
    header.extend(struct.pack("<I", shard_id))
    header.extend(struct.pack("<I", 0))
    header.extend(b"\x00" * (HEADER_SIZE - len(header)))
    assert len(header) == HEADER_SIZE, len(header)

    with open(path, "wb") as f:
        f.write(header)
        np.asarray(sequences, dtype="<u4").tofile(f)


def prepare(parquet_files, output_dir, tokenizer_path, max_tokens, seq_len=256,
            sequences_per_shard=256, batch_size=1024):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("shard_*.bin"):
        old.unlink()

    tok = Tokenizer.from_file(tokenizer_path)
    vocab_size = tok.get_vocab_size()
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError("Tokenizer has no <|endoftext|> token")

    total_sequences = (max_tokens + seq_len - 1) // seq_len
    sequences_per_shard = max(1, min(sequences_per_shard, total_sequences))
    total_shards = (total_sequences + sequences_per_shard - 1) // sequences_per_shard
    print(f"Target: {max_tokens:,} tokens -> {total_sequences:,} sequences in {total_shards} shards")

    token_buffer = []
    shard_sequences = []
    shard_id = 0
    written_tokens = 0
    written_sequences = 0
    seen_docs = 0

    def flush_shard():
        nonlocal shard_id, shard_sequences, written_tokens, written_sequences
        if not shard_sequences:
            return
        path = output_dir / f"shard_{shard_id:05d}.bin"
        write_shard(path, shard_sequences, seq_len, vocab_size, total_shards, shard_id)
        written_sequences += len(shard_sequences)
        shard_id += 1
        shard_sequences = []

    for pf_path in parquet_files:
        if written_sequences >= total_sequences:
            break
        print(f"Reading {pf_path}", flush=True)
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
            texts = batch.column(0).to_pylist()
            encodings = tok.encode_batch(texts, add_special_tokens=False)
            for enc in encodings:
                ids = enc.ids
                # Trim overly long single documents to avoid wasting memory.
                if len(ids) > 4096:
                    ids = ids[:4096]
                token_buffer.extend(ids)
                token_buffer.append(eos_id)
                seen_docs += 1
                buffered_tokens = (len(shard_sequences) * seq_len) + len(token_buffer)
                # Fill as many full sequences as possible.
                while len(token_buffer) >= seq_len:
                    seq = token_buffer[:seq_len]
                    del token_buffer[:seq_len]
                    shard_sequences.append(seq)
                    written_tokens += seq_len
                    if len(shard_sequences) >= sequences_per_shard:
                        flush_shard()
                    if written_sequences >= total_sequences:
                        token_buffer.clear()
                        break
                if written_sequences >= total_sequences:
                    break
            if written_sequences >= total_sequences:
                break

    # Pad the final partial sequence with EOS tokens if needed.
    if (written_sequences < total_sequences):
        while len(shard_sequences) < total_sequences % sequences_per_shard or (total_sequences % sequences_per_shard == 0 and len(shard_sequences) > 0):
            token_buffer.extend([eos_id] * seq_len)
            while len(token_buffer) >= seq_len and len(shard_sequences) < sequences_per_shard:
                seq = token_buffer[:seq_len]
                del token_buffer[:seq_len]
                shard_sequences.append(seq)
                written_tokens += seq_len
            if len(shard_sequences) >= sequences_per_shard:
                flush_shard()
            if written_sequences + len(shard_sequences) >= total_sequences:
                break

    # Final shard may be partially filled; pad with EOS to match header count.
    if shard_sequences:
        flush_shard()

    # Ensure exact total_sequences: truncate or pad last shard if uneven.
    # (Normal path already matches because sequences_per_shard divides the target
    # once capped; handle remainder cleanly just in case.)
    shard_files = sorted(output_dir.glob("shard_*.bin"))
    actual_sequences = 0
    for p in shard_files:
        with open(p, "rb") as f:
            h = f.read(HEADER_SIZE)
            actual_sequences += struct.unpack("<Q", h[13:21])[0]

    # Rewrite uneven final shard if needed.
    if actual_sequences != total_sequences:
        raise RuntimeError(f"Sequence count mismatch: wrote {actual_sequences}, wanted {total_sequences}")

    # Ensure header num_shards is accurate for every shard.
    for p in shard_files:
        with open(p, "r+b") as f:
            h = bytearray(f.read(HEADER_SIZE))
            h[29:33] = struct.pack("<I", len(shard_files))
            f.seek(0)
            f.write(h)

    meta = {
        "tokenizer": str(tokenizer_path),
        "vocab_size": vocab_size,
        "sequence_length": seq_len,
        "num_shards": len(shard_files),
        "total_sequences": total_sequences,
        "total_tokens": total_sequences * seq_len,
        "documents": seen_docs,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(shard_files)} shards, {total_sequences * seq_len:,} tokens from {seen_docs:,} stories to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/english/tinystories/data/*.parquet")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--max-tokens", type=int, default=20_000_000)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--sequences-per-shard", type=int, default=256)
    args = parser.parse_args()

    files = sorted(glob.glob(args.input))
    if not files:
        raise SystemExit(f"No parquet files matched: {args.input}")
    prepare(files, args.output, args.tokenizer, args.max_tokens,
            seq_len=args.seq_len, sequences_per_shard=args.sequences_per_shard)


if __name__ == "__main__":
    main()
