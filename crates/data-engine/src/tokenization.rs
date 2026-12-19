//! Tokenization using Hugging Face tokenizers

use crate::language_id::LanguageIdentifiedDocument;
use anyhow::Result;
use rayon::prelude::*;
use std::path::Path;
use tokenizers::Tokenizer;
use tracing::{debug, info};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TokenizedDocument {
    pub tokens: Vec<u32>,
    pub language: String,
    pub language_confidence: f64,
    pub script: String,
    pub num_tokens: usize,
    pub hash: String,
    pub source_url: Option<String>,
    pub license: Option<String>,
}

pub fn tokenize(documents: Vec<LanguageIdentifiedDocument>, engine_config: &crate::DataEngineConfig) -> Result<Vec<TokenizedDocument>> {
    info!("Tokenizing {} documents", documents.len());
    
    // Load tokenizer
    let tokenizer = Tokenizer::from_file(&engine_config.tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;
    
    // Try multiple possible BOS/EOS token names (support different tokenizer formats)
    let bos_token_id = tokenizer.token_to_id("<|bos|>")
        .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
        .or_else(|| tokenizer.token_to_id("<s>"))
        .ok_or_else(|| anyhow::anyhow!("BOS token not found in tokenizer (tried <|bos|>, <|endoftext|>, <s>)"))? as u32;
    
    let eos_token_id = tokenizer.token_to_id("<|eos|>")
        .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
        .or_else(|| tokenizer.token_to_id("</s>"))
        .ok_or_else(|| anyhow::anyhow!("EOS token not found in tokenizer (tried <|eos|>, <|endoftext|>, </s>)"))? as u32;
    
    let tokenized: Vec<TokenizedDocument> = documents
        .into_par_iter()
        .filter_map(|doc| {
            match tokenize_document(doc, &tokenizer, bos_token_id, eos_token_id, engine_config.vocab_size) {
                Ok(t) => Some(t),
                Err(e) => {
                    tracing::warn!("Tokenization failed: {}", e);
                    None
                }
            }
        })
        .collect();
    
    let total_tokens: usize = tokenized.iter().map(|d| d.num_tokens).sum();
    info!("Tokenization complete: {} documents, {} total tokens", tokenized.len(), total_tokens);
    
    Ok(tokenized)
}

fn tokenize_document(
    doc: LanguageIdentifiedDocument,
    tokenizer: &Tokenizer,
    bos_token_id: u32,
    eos_token_id: u32,
    vocab_size: usize,
) -> Result<TokenizedDocument> {
    let encoding = tokenizer.encode(doc.content.clone(), true)
        .map_err(|e| anyhow::anyhow!("Encoding failed: {}", e))?;
    
    let mut tokens = encoding.get_ids().to_vec();
    
    // Prepend BOS token
    tokens.insert(0, bos_token_id);
    
    // Append EOS token
    tokens.push(eos_token_id);
    
    // Verify vocab size
    for &token in &tokens {
        if token as usize >= vocab_size {
            return Err(anyhow::anyhow!("Token {} exceeds vocab size {}", token, vocab_size));
        }
    }
    
    let num_tokens = tokens.len();
    
    Ok(TokenizedDocument {
        tokens,
        language: doc.language,
        language_confidence: doc.language_confidence,
        script: doc.script,
        num_tokens,
        hash: doc.hash,
        source_url: doc.source_url,
        license: doc.license,
    })
}

// Note: Tokenizer training is done in Python for now due to tokenizers crate API instability.
// Use the Python tokenizer training script instead.
pub fn train_tokenizer(_documents: Vec<LanguageIdentifiedDocument>, _config: &crate::config::TokenizationConfig) -> Result<()> {
    Err(anyhow::anyhow!("Tokenizer training not implemented in Rust. Use Python tokenizer training."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::language_id::LanguageIdentifiedDocument;
    use std::path::PathBuf;
    
    #[test]
    fn test_tokenize_document() {
        // This test would need a real tokenizer file
        // For now, just verify the structure compiles
    }
}