//! KS LoopMoE Tokenizer

use anyhow::Result;
use std::path::Path;
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::tokenizer::{Tokenizer as TkTokenizer, Result as TkResult};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::trainers::bpe::BpeTrainer;
use tokenizers::normalizers::nfc::NFC;
use tokenizers::normalizers::Sequence as NormalizerSequence;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;

#[derive(Debug, Clone)]
pub struct LoopMoETokenizer {
    tokenizer: Tokenizer,
    bos_token_id: u32,
    eos_token_id: u32,
    pad_token_id: u32,
    unk_token_id: u32,
    mask_token_id: u32,
}

impl LoopMoETokenizer {
    pub fn from_file(path: &str) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;
        
        let bos_token_id = tokenizer.token_to_id("<|bos|>")
            .ok_or_else(|| anyhow::anyhow!("BOS token not found"))? as u32;
        let eos_token_id = tokenizer.token_to_id("<|eos|>")
            .ok_or_else(|| anyhow::anyhow!("EOS token not found"))? as u32;
        let pad_token_id = tokenizer.token_to_id("<|pad|>")
            .ok_or_else(|| anyhow::anyhow!("PAD token not found"))? as u32;
        let unk_token_id = tokenizer.token_to_id("<|unk|>")
            .ok_or_else(|| anyhow::anyhow!("UNK token not found"))? as u32;
        let mask_token_id = tokenizer.token_to_id("<|mask|>")
            .ok_or_else(|| anyhow::anyhow!("MASK token not found"))? as u32;
        
        Ok(Self {
            tokenizer,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            unk_token_id,
            mask_token_id,
        })
    }
    
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let encoding = self.tokenizer.encode(text, add_special).unwrap();
        encoding.get_ids().iter().map(|&x| x as u32).collect()
    }
    
    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        let ids: Vec<u32> = tokens.iter().map(|&x| x as u32).collect();
        self.tokenizer.decode(&ids, skip_special).unwrap()
    }
    
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }
    
    pub fn bos_id(&self) -> u32 { self.bos_token_id }
    pub fn eos_id(&self) -> u32 { self.eos_token_id }
    pub fn pad_id(&self) -> u32 { self.pad_token_id }
    pub fn unk_id(&self) -> u32 { self.unk_token_id }
    pub fn mask_id(&self) -> u32 { self.mask_token_id }
    
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token).map(|x| x as u32)
    }
    
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }
    
    /// Train a new tokenizer from text files
    pub fn train_from_files(
        input_files: &[impl AsRef<Path>],
        vocab_size: usize,
        output_path: &str,
    ) -> Result<()> {
        println!("Training tokenizer on {} files...", input_files.len());
        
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
            .vocab_size(vocab_size)
            .min_frequency(2)
            .show_progress(true)
            .special_tokens(vec![
                "<|bos|>".into(),
                "<|eos|>".into(),
                "<|pad|>".into(),
                "<|unk|>".into(),
                "<|mask|>".into(),
            ])
            .build();
        
        // Convert input files to strings
        let file_paths: Vec<String> = input_files
            .iter()
            .map(|p| p.as_ref().to_string_lossy().to_string())
            .collect();
        
        // Train from files
        tokenizer.train_from_files(&mut trainer, file_paths).map_err(|e| anyhow::anyhow!("{}", e))?;
        
        // Save
        tokenizer.save(output_path, false).map_err(|e| anyhow::anyhow!("{}", e))?;
        
        println!("Tokenizer saved to {}", output_path);
        println!("Vocab size: {}", tokenizer.get_vocab_size(true));
        
        // Test
        let test_text = "Hello, world! This is a test.";
        let encoding = tokenizer.encode(test_text, true).unwrap();
        println!("Test encoding: {:?}", encoding.get_tokens());
        println!("Test IDs: {:?}", encoding.get_ids());
        
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_tokenizer_roundtrip() {
        // Would need a real tokenizer file
    }
}