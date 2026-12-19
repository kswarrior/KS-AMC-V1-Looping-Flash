//! Configuration structures for the data engine

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestionConfig {
    pub input_paths: Vec<PathBuf>,
    pub recursive: bool,
    pub file_extensions: Vec<String>,
    pub max_file_size_mb: usize,
    pub encoding: String,
}

impl Default for IngestionConfig {
    fn default() -> Self {
        Self {
            input_paths: vec![],
            recursive: true,
            file_extensions: vec![
                "py".into(), "js".into(), "ts".into(), "tsx".into(),
                "rs".into(), "go".into(), "java".into(),
                "cpp".into(), "cc".into(), "cxx".into(), "c".into(), "h".into(), "hpp".into(),
                "md".into(), "txt".into(), "rst".into(),
            ],
            max_file_size_mb: 10,
            encoding: "utf-8".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleaningConfig {
    pub remove_comments: bool,
    pub normalize_whitespace: bool,
    pub min_line_length: usize,
    pub max_line_length: usize,
    pub remove_boilerplate: bool,
    pub allowed_languages: Vec<String>,
}

impl Default for CleaningConfig {
    fn default() -> Self {
        Self {
            remove_comments: true,
            normalize_whitespace: true,
            min_line_length: 3,
            max_line_length: 500,
            remove_boilerplate: true,
            allowed_languages: vec![],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DedupConfig {
    pub exact_enabled: bool,
    pub minhash_enabled: bool,
    pub minhash_num_hashes: usize,
    pub minhash_bands: usize,
    pub minhash_rows_per_band: usize,
    pub minhash_threshold: f64,
    pub bloom_filter_size: usize,
}

impl Default for DedupConfig {
    fn default() -> Self {
        Self {
            exact_enabled: true,
            minhash_enabled: true,
            minhash_num_hashes: 64,
            minhash_bands: 16,
            minhash_rows_per_band: 4,
            minhash_threshold: 0.85,
            bloom_filter_size: 1_000_000_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizationConfig {
    pub tokenizer_path: PathBuf,
    pub sequence_length: usize,
    pub vocab_size: usize,
    pub bos_token: String,
    pub eos_token: String,
    pub pad_token: String,
    pub num_threads: usize,
}

impl Default for TokenizationConfig {
    fn default() -> Self {
        Self {
            tokenizer_path: PathBuf::from("./tokenizer.json"),
            sequence_length: 2048,
            vocab_size: 32768,
            bos_token: "<|bos|>".into(),
            eos_token: "<|eos|>".into(),
            pad_token: "<|pad|>".into(),
            num_threads: 4,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardingConfig {
    pub output_dir: PathBuf,
    pub num_shards: usize,
    pub shard_size_mb: usize,
    pub compression: String,
    pub pack_sequences: bool,
}

impl Default for ShardingConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("./data/shards"),
            num_shards: 1024,
            shard_size_mb: 100,
            compression: "zstd".into(),
            pack_sequences: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceConfig {
    pub output_path: PathBuf,
    pub include_license: bool,
    pub include_source_url: bool,
    pub include_hash: bool,
    pub include_language: bool,
    pub include_stats: bool,
}

impl Default for ProvenanceConfig {
    fn default() -> Self {
        Self {
            output_path: PathBuf::from("./data/manifest.jsonl"),
            include_license: true,
            include_source_url: true,
            include_hash: true,
            include_language: true,
            include_stats: true,
        }
    }
}