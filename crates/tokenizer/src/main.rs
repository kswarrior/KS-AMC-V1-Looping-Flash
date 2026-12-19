//! KS LoopMoE Tokenizer CLI

use clap::{Parser, Subcommand};
use ks_tokenizer::LoopMoETokenizer;
use std::path::PathBuf;
use tracing_subscriber::{EnvFilter, fmt};

#[derive(Parser, Debug)]
#[command(name = "ks-tokenizer", version, about = "KS LoopMoE Tokenizer")]
struct Args {
    #[command(subcommand)]
    command: Command,
    
    #[arg(long, default_value = "info")]
    log_level: String,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Train a new tokenizer
    Train {
        /// Input text files (one document per line)
        #[arg(short, long, value_delimiter = ',', num_args = 1..)]
        input: Vec<PathBuf>,
        
        /// Output tokenizer path
        #[arg(short, long, default_value = "./tokenizer.json")]
        output: PathBuf,
        
        /// Vocabulary size
        #[arg(long, default_value = "32768")]
        vocab_size: usize,
    },
    
    /// Encode text
    Encode {
        /// Tokenizer path
        #[arg(short, long, default_value = "./tokenizer.json")]
        tokenizer: PathBuf,
        
        /// Text to encode
        #[arg(short, long)]
        text: String,
        
        /// Don't add special tokens
        #[arg(long)]
        no_special: bool,
    },
    
    /// Decode tokens
    Decode {
        /// Tokenizer path
        #[arg(short, long, default_value = "./tokenizer.json")]
        tokenizer: PathBuf,
        
        /// Space-separated token IDs
        #[arg(short, long)]
        tokens: String,
        
        /// Skip special tokens
        #[arg(long)]
        skip_special: bool,
    },
    
    /// Show tokenizer info
    Info {
        /// Tokenizer path
        #[arg(short, long, default_value = "./tokenizer.json")]
        tokenizer: PathBuf,
    },
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(&args.log_level));
    fmt().with_env_filter(filter).init();
    
    match args.command {
        Command::Train { input, output, vocab_size } => {
            let texts = read_input_files(&input)?;
            LoopMoETokenizer::train_from_iterator(texts, vocab_size, &output)?;
            println!("Tokenizer trained and saved to {}", output.display());
        }
        Command::Encode { tokenizer, text, no_special } => {
            let tk = LoopMoETokenizer::from_file(&tokenizer)?;
            let tokens = tk.encode(&text, !no_special);
            println!("Tokens: {:?}", tokens);
            println!("IDs: {}", tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        }
        Command::Decode { tokenizer, tokens, skip_special } => {
            let tk = LoopMoETokenizer::from_file(&tokenizer)?;
            let ids: Vec<u32> = tokens.split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            let text = tk.decode(&ids, skip_special);
            println!("Decoded: {}", text);
        }
        Command::Info { tokenizer } => {
            let tk = LoopMoETokenizer::from_file(&tokenizer)?;
            println!("Vocab size: {}", tk.vocab_size());
            println!("BOS: {} ({})", tk.bos_id(), tk.id_to_token(tk.bos_id()).unwrap_or_default());
            println!("EOS: {} ({})", tk.eos_id(), tk.id_to_token(tk.eos_id()).unwrap_or_default());
            println!("PAD: {} ({})", tk.pad_id(), tk.id_to_token(tk.pad_id()).unwrap_or_default());
            println!("UNK: {} ({})", tk.unk_id(), tk.id_to_token(tk.unk_id()).unwrap_or_default());
            println!("MASK: {} ({})", tk.mask_id(), tk.id_to_token(tk.mask_id()).unwrap_or_default());
        }
    }
    
    Ok(())
}

fn read_input_files(paths: &[PathBuf]) -> anyhow::Result<impl Iterator<Item = String>> {
    let all_lines: Vec<String> = paths.iter()
        .flat_map(|p| {
            std::fs::read_to_string(p)
                .unwrap_or_default()
                .lines()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
        })
        .collect();
    
    Ok(all_lines.into_iter())
}