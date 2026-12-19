//! KS AMC V1 Looping Flash Data Engine CLI

use clap::Parser;
use ks_data_engine::{DataEngineConfig, run_pipeline};
use std::path::PathBuf;
use tracing_subscriber::{EnvFilter, fmt};

#[derive(Parser, Debug)]
#[command(name = "ks-data-engine", version, about = "KS AMC V1 Looping Flash Data Processing Pipeline")]
struct Args {
    /// Input paths (files or directories)
    #[arg(short, long, value_delimiter = ',', num_args = 1..)]
    input: Vec<PathBuf>,
    
    /// Output directory for processed data
    #[arg(short, long, default_value = "./data/processed")]
    output: PathBuf,
    
    /// Path to tokenizer JSON
    #[arg(long, default_value = "./tokenizer.json")]
    tokenizer: PathBuf,
    
    /// Sequence length
    #[arg(long, default_value = "2048")]
    seq_len: usize,
    
    /// Vocabulary size
    #[arg(long, default_value = "32768")]
    vocab_size: usize,
    
    /// Number of output shards
    #[arg(long, default_value = "1024")]
    shards: usize,
    
    /// Languages to include
    #[arg(long, value_delimiter = ',', default_value = "python,javascript,typescript,rust,go,java,cpp,c")]
    languages: Vec<String>,
    
    /// Minimum document characters
    #[arg(long, default_value = "100")]
    min_chars: usize,
    
    /// Maximum document characters
    #[arg(long, default_value = "1000000")]
    max_chars: usize,
    
    /// Enable exact deduplication
    #[arg(long, default_value = "true")]
    dedup_exact: bool,
    
    /// Enable MinHash near-deduplication
    #[arg(long, default_value = "true")]
    dedup_minhash: bool,
    
    /// Number of MinHash bands
    #[arg(long, default_value = "16")]
    minhash_bands: usize,
    
    /// MinHash rows per band
    #[arg(long, default_value = "4")]
    minhash_rows: usize,
    
    /// Number of threads
    #[arg(short, long)]
    threads: Option<usize>,
    
    /// Buffer size
    #[arg(long, default_value = "10000")]
    buffer: usize,
    
    /// Log level
    #[arg(long, default_value = "info")]
    log_level: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    
    // Initialize tracing
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(&args.log_level));
    fmt().with_env_filter(filter).init();
    
    let config = DataEngineConfig {
        input_paths: args.input,
        output_dir: args.output,
        tokenizer_path: args.tokenizer,
        sequence_length: args.seq_len,
        vocab_size: args.vocab_size,
        num_shards: args.shards,
        languages: args.languages,
        min_doc_chars: args.min_chars,
        max_doc_chars: args.max_chars,
        dedup_exact: args.dedup_exact,
        dedup_minhash: args.dedup_minhash,
        minhash_bands: args.minhash_bands,
        minhash_rows_per_band: args.minhash_rows,
        num_threads: args.threads.unwrap_or_else(num_cpus::get),
        buffer_size: args.buffer,
    };
    
    if config.input_paths.is_empty() {
        eprintln!("Error: At least one input path required");
        std::process::exit(1);
    }
    
    run_pipeline(config)?;
    
    println!("Data pipeline completed successfully!");
    Ok(())
}