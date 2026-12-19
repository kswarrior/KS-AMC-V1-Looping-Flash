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
    
    let bos_token_id = tokenizer.token_to_id(&engine_config.tokenizer.bos_token)
        .ok_or_else(|| anyhow::anyhow!("BOS token not found in tokenizer"))? as u32;
    let eos_token_id = tokenizer.token_to_id(&engine_config.tokenizer.eos_token)
        .ok_or_else(|| anyhow::anyhow!("EOS token not found in tokenizer"))? as u32;
    
    let tokenized: Vec<TokenizedDocument> = documents
        .into_par_iter()
        .filter_map(|doc| {
            match tokenize_document(doc, &tokenizer, bos_token_id, eos_token_id) {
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
        if token >= 32768 {
            return Err(anyhow::anyhow!("Token {} exceeds vocab size", token));
        }
    }
    
    Ok(TokenizedDocument {
        tokens,
        language: doc.language,
        language_confidence: doc.language_confidence,
        script: doc.script,
        num_tokens: tokens.len(),
        hash: doc.hash,
        source_url: doc.source_url,
        license: doc.license,
    })
}

pub fn train_tokenizer(documents: Vec<LanguageIdentifiedDocument>, config: &crate::config::TokenizationConfig) -> Result<()> {
    info!("Training tokenizer on {} documents", documents.len());
    
    use tokenizers::models::bpe::BPE;
    use tokenizers::tokenizer::{Tokenizer as TkTokenizer, Result as TkResult};
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::trainers::bpe::BpeTrainer;
    use tokenizers::normalizers::nfc::NFC;
    use tokenizers::normalizers::Sequence as NormalizerSequence;
    use tokenizers::pre_tokenizers::PreTokenizerWrapper;
    
    // Create BPE model
    let bpe = BPE::default();
    let mut tokenizer = TkTokenizer::new(bpe);
    
    // Normalizer
    let normalizer = NormalizerSequence::new(vec![Box::new(NFC)]);
    tokenizer.with_normalizer(normalizer);
    
    // Pre-tokenizer
    let pre_tokenizer = ByteLevel::default();
    tokenizer.with_pre_tokenizer(PreTokenizerWrapper::ByteLevel(pre_tokenizer));
    
    // Trainer
    let mut trainer = BpeTrainer::builder()
        .vocab_size(config.vocab_size)
        .min_frequency(2)
        .show_progress(true)
        .special_tokens(vec![
            config.bos_token.clone(),
            config.eos_token.clone(),
            config.pad_token.clone(),
            "<|unk|>".into(),
            "<|mask|>".into(),
        ])
        .build();
    
    // Train from iterator
    let texts: Vec<String> = documents.into_iter().map(|d| d.content).collect();
    tokenizer.train_from_iterator(texts.into_iter(), &mut trainer)?;
    
    // Save
    tokenizer.save(&config.tokenizer_path, false)?;
    
    info!("Tokenizer saved to {}", config.tokenizer_path.display());
    Ok(())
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