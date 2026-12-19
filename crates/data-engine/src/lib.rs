//! KS AMC V1 Looping Flash Data Engine
//! 
//! High-performance dataset ingestion, cleaning, deduplication, tokenization,
//! and sharded binary dataset writing for code-specialized LLM training.

pub mod ingestion;
pub mod cleaning;
pub mod deduplication;
pub mod language_id;
pub mod tokenization;
pub mod packing;
pub mod sharding;
pub mod provenance;
pub mod config;

use anyhow::Result;
use rayon::prelude::*;
use std::path::PathBuf;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DataEngineConfig {
    pub input_paths: Vec<PathBuf>,
    pub output_dir: PathBuf,
    pub tokenizer_path: PathBuf,
    pub sequence_length: usize,
    pub vocab_size: usize,
    pub num_shards: usize,
    pub languages: Vec<String>,
    pub min_doc_chars: usize,
    pub max_doc_chars: usize,
    pub dedup_exact: bool,
    pub dedup_minhash: bool,
    pub minhash_bands: usize,
    pub minhash_rows_per_band: usize,
    pub num_threads: usize,
    pub buffer_size: usize,
}

impl Default for DataEngineConfig {
    fn default() -> Self {
        Self {
            input_paths: vec![],
            output_dir: PathBuf::from("./data/processed"),
            tokenizer_path: PathBuf::from("./tokenizer.json"),
            sequence_length: 2048,
            vocab_size: 32768,
            num_shards: 1024,
            languages: vec![
                "python".into(),
                "javascript".into(),
                "typescript".into(),
                "rust".into(),
                "go".into(),
                "java".into(),
                "cpp".into(),
                "c".into(),
            ],
            min_doc_chars: 100,
            max_doc_chars: 1_000_000,
            dedup_exact: true,
            dedup_minhash: true,
            minhash_bands: 16,
            minhash_rows_per_band: 4,
            num_threads: num_cpus::get(),
            buffer_size: 10000,
        }
    }
}

pub fn run_pipeline(config: DataEngineConfig) -> Result<()> {
    tracing::info!("Starting KS AMC V1 Looping Flash data pipeline");
    
    // Stage 1: Ingestion
    let documents = ingestion::ingest(&config)?;
    tracing::info!("Ingested {} raw documents", documents.len());
    
    // Stage 2: Cleaning
    let documents = cleaning::clean(documents, &config)?;
    tracing::info!("After cleaning: {} documents", documents.len());
    
    // Stage 3: Exact deduplication (on cleaned documents)
    let documents = if config.dedup_exact {
        deduplication::exact_dedup(&documents)?
    } else {
        documents
    };
    tracing::info!("After exact dedup: {} documents", documents.len());
    
    // Stage 4: Near-deduplication (MinHash LSH)
    let documents = if config.dedup_minhash {
        deduplication::minhash_dedup(&documents, &config)?
    } else {
        documents
    };
    tracing::info!("After minhash dedup: {} documents", documents.len());
    
    // Stage 5: Language identification
    let documents = language_id::identify(documents, &config)?;
    tracing::info!("Language identification complete");
    
    // Clone for provenance (will be moved into tokenization)
    let documents_for_provenance = documents.clone();
    
    // Stage 6: Tokenization
    let tokenized = tokenization::tokenize(documents, &config)?;
    tracing::info!("Tokenized {} documents", tokenized.len());
    
    // Stage 7: Packing + Sharding
    sharding::write_shards(tokenized, &config)?;
    tracing::info!("Shard writing complete");
    
    // Stage 8: Provenance metadata
    provenance::write_manifest_jsonl(&documents_for_provenance, &config, &std::collections::HashMap::new())?;
    tracing::info!("Manifest written");
    
    Ok(())
}