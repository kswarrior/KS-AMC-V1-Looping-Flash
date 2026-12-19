//! Memory-efficient sharded binary dataset writing

use crate::packing::{PackedSequence, create_attention_mask, create_doc_index};
use crate::config::ShardingConfig;
use anyhow::Result;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use memmap2::MmapOptions;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use tracing::{info, warn};

/// Binary format:
/// - Header (64 bytes): magic, version, num_sequences, sequence_length, vocab_size, num_shards, shard_id, flags
/// - Sequences: contiguous u32 tokens [num_sequences * sequence_length]
/// - Attention masks: contiguous u8 [num_sequences * sequence_length] 
/// - Doc indices: contiguous i32 [num_sequences * sequence_length]

const MAGIC: &[u8; 8] = b"KSLOOPMOE";
const VERSION: u32 = 1;

#[derive(Debug)]
pub struct ShardWriter {
    file: BufWriter<File>,
    mmap: Option<memmap2::MmapMut>,
    header: ShardHeader,
    sequences_written: usize,
    sequence_length: usize,
}

#[derive(Debug, Clone)]
#[repr(C)]
pub struct ShardHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub num_sequences: u64,
    pub sequence_length: u32,
    pub vocab_size: u32,
    pub num_shards: u32,
    pub shard_id: u32,
    pub flags: u32,
    pub reserved: [u8; 24],
}

impl ShardHeader {
    pub fn new(sequence_length: usize, vocab_size: usize, num_shards: usize, shard_id: usize) -> Self {
        Self {
            magic: *MAGIC,
            version: VERSION,
            num_sequences: 0,
            sequence_length: sequence_length as u32,
            vocab_size: vocab_size as u32,
            num_shards: num_shards as u32,
            shard_id: shard_id as u32,
            flags: 0,
            reserved: [0; 24],
        }
    }
    
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64);
        buf.extend_from_slice(&self.magic);
        buf.write_u32::<LittleEndian>(self.version).unwrap();
        buf.write_u64::<LittleEndian>(self.num_sequences).unwrap();
        buf.write_u32::<LittleEndian>(self.sequence_length).unwrap();
        buf.write_u32::<LittleEndian>(self.vocab_size).unwrap();
        buf.write_u32::<LittleEndian>(self.num_shards).unwrap();
        buf.write_u32::<LittleEndian>(self.shard_id).unwrap();
        buf.write_u32::<LittleEndian>(self.flags).unwrap();
        buf.extend_from_slice(&self.reserved);
        assert_eq!(buf.len(), 64);
        buf
    }
    
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 64 {
            return Err(anyhow::anyhow!("Header too small"));
        }
        let mut cursor = std::io::Cursor::new(bytes);
        let mut magic = [0u8; 8];
        cursor.read_exact(&mut magic)?;
        if magic != *MAGIC {
            return Err(anyhow::anyhow!("Invalid magic"));
        }
        let version = cursor.read_u32::<LittleEndian>()?;
        let num_sequences = cursor.read_u64::<LittleEndian>()?;
        let sequence_length = cursor.read_u32::<LittleEndian>()?;
        let vocab_size = cursor.read_u32::<LittleEndian>()?;
        let num_shards = cursor.read_u32::<LittleEndian>()?;
        let shard_id = cursor.read_u32::<LittleEndian>()?;
        let flags = cursor.read_u32::<LittleEndian>()?;
        let mut reserved = [0u8; 24];
        cursor.read_exact(&mut reserved)?;
        Ok(Self {
            magic,
            version,
            num_sequences,
            sequence_length,
            vocab_size,
            num_shards,
            shard_id,
            flags,
            reserved,
        })
    }
}

impl ShardWriter {
    pub fn create(path: &Path, sequence_length: usize, vocab_size: usize, num_shards: usize, shard_id: usize) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        
        let mut writer = BufWriter::new(file);
        let header = ShardHeader::new(sequence_length, vocab_size, num_shards, shard_id);
        writer.write_all(&header.to_bytes())?;
        
        Ok(Self {
            file: writer,
            mmap: None,
            header,
            sequences_written: 0,
            sequence_length,
        })
    }
    
    pub fn write_sequence(&mut self, sequence: &PackedSequence) -> Result<()> {
        assert_eq!(sequence.tokens.len(), self.sequence_length);
        
        // Write tokens
        for &token in &sequence.tokens {
            self.file.write_u32::<LittleEndian>(token)?;
        }
        
        self.sequences_written += 1;
        self.header.num_sequences = self.sequences_written as u64;
        
        Ok(())
    }
    
    pub fn finalize(mut self) -> Result<()> {
        self.file.flush()?;
        // Rewrite header with final count
        let mut file = self.file.into_inner()?;
        file.seek(std::io::SeekFrom::Start(0))?;
        file.write_all(&self.header.to_bytes())?;
        file.flush()?;
        Ok(())
    }
}

pub fn write_shards(
    tokenized: Vec<crate::tokenization::TokenizedDocument>,
    engine_config: &crate::DataEngineConfig,
) -> Result<()> {
    let sharding_config = ShardingConfig::default();
    
    std::fs::create_dir_all(&sharding_config.output_dir)?;
    
    info!("Packing sequences...");
    let packed = crate::packing::pack_sequences(
        tokenized,
        engine_config.sequence_length,
        sharding_config.pack_sequences,
    )?;
    
    info!("Writing {} sequences to {} shards", packed.len(), sharding_config.num_shards);
    
    // Distribute sequences across shards
    let sequences_per_shard = (packed.len() + sharding_config.num_shards - 1) / sharding_config.num_shards;
    
    for shard_id in 0..sharding_config.num_shards {
        let start = shard_id * sequences_per_shard;
        let end = std::cmp::min(start + sequences_per_shard, packed.len());
        
        if start >= end {
            break;
        }
        
        let shard_sequences = &packed[start..end];
        let shard_path = sharding_config.output_dir.join(format!("shard_{:05d}.bin", shard_id));
        
        let mut writer = ShardWriter::create(
            &shard_path,
            engine_config.sequence_length,
            engine_config.vocab_size,
            sharding_config.num_shards,
            shard_id,
        )?;
        
        for seq in shard_sequences {
            writer.write_sequence(seq)?;
        }
        
        writer.finalize()?;
        info!("Shard {} written: {} sequences", shard_id, shard_sequences.len());
    }
    
    // Write attention masks and doc indices as separate files
    write_auxiliary_files(&packed, &sharding_config, engine_config.sequence_length)?;
    
    Ok(())
}

fn write_auxiliary_files(
    packed: &[PackedSequence],
    config: &ShardingConfig,
    sequence_length: usize,
) -> Result<()> {
    let attention_masks = create_attention_mask(packed);
    let doc_indices = create_doc_index(packed);
    
    let sequences_per_shard = (packed.len() + config.num_shards - 1) / config.num_shards;
    
    for shard_id in 0..config.num_shards {
        let start = shard_id * sequences_per_shard;
        let end = std::cmp::min(start + sequences_per_shard, packed.len());
        
        if start >= end {
            break;
        }
        
        // Write attention mask
        let mask_path = config.output_dir.join(format!("mask_{:05d}.bin", shard_id));
        let mut mask_file = BufWriter::new(File::create(&mask_path)?);
        for seq_idx in start..end {
            for &mask in &attention_masks[seq_idx] {
                mask_file.write_all(&[mask])?;
            }
        }
        mask_file.flush()?;
        
        // Write doc indices
        let doc_path = config.output_dir.join(format!("docidx_{:05d}.bin", shard_id));
        let mut doc_file = BufWriter::new(File::create(&doc_path)?);
        for seq_idx in start..end {
            for &idx in &doc_indices[seq_idx] {
                doc_file.write_i32::<LittleEndian>(idx)?;
            }
        }
        doc_file.flush()?;
    }
    
    Ok(())
}

pub struct ShardReader {
    mmap: memmap2::Mmap,
    header: ShardHeader,
    sequence_length: usize,
    token_offset: usize,
    mask_offset: usize,
    docidx_offset: usize,
}

impl ShardReader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        
        let header = ShardHeader::from_bytes(&mmap[..64])?;
        let sequence_length = header.sequence_length as usize;
        let num_sequences = header.num_sequences as usize;
        
        let token_offset = 64;
        let mask_offset = token_offset + num_sequences * sequence_length * 4;
        let docidx_offset = mask_offset + num_sequences * sequence_length;
        
        Ok(Self {
            mmap,
            header,
            sequence_length,
            token_offset,
            mask_offset,
            docidx_offset,
        })
    }
    
    pub fn num_sequences(&self) -> usize {
        self.header.num_sequences as usize
    }
    
    pub fn sequence_length(&self) -> usize {
        self.sequence_length
    }
    
    pub fn get_sequence(&self, idx: usize) -> Option<&[u32]> {
        if idx >= self.num_sequences() {
            return None;
        }
        let start = self.token_offset + idx * self.sequence_length * 4;
        let end = start + self.sequence_length * 4;
        let bytes = &self.mmap[start..end];
        // Safe because we know the alignment
        Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u32, self.sequence_length) })
    }
    
    pub fn get_mask(&self, idx: usize) -> Option<&[u8]> {
        if idx >= self.num_sequences() {
            return None;
        }
        let start = self.mask_offset + idx * self.sequence_length;
        let end = start + self.sequence_length;
        Some(&self.mmap[start..end])
    }
    
    pub fn get_docidx(&self, idx: usize) -> Option<&[i32]> {
        if idx >= self.num_sequences() {
            return None;
        }
        let start = self.docidx_offset + idx * self.sequence_length * 4;
        let end = start + self.sequence_length * 4;
        let bytes = &self.mmap[start..end];
        Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i32, self.sequence_length) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packing::PackedSequence;
    use tempfile::tempdir;
    
    #[test]
    fn test_shard_write_read() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test_shard.bin");
        
        let mut writer = ShardWriter::create(&path, 8, 32768, 1, 0).unwrap();
        
        let seq = PackedSequence {
            tokens: vec![1, 2, 3, 4, 5, 6, 7, 8],
            document_ids: vec![0, 0, 0, 0, 0, 0, 0, 0],
            sequence_id: 0,
        };
        
        writer.write_sequence(&seq).unwrap();
        writer.finalize().unwrap();
        
        let reader = ShardReader::open(&path).unwrap();
        assert_eq!(reader.num_sequences(), 1);
        assert_eq!(reader.sequence_length(), 8);
        
        let tokens = reader.get_sequence(0).unwrap();
        assert_eq!(tokens, &[1, 2, 3, 4, 5, 6, 7, 8]);
    }
}