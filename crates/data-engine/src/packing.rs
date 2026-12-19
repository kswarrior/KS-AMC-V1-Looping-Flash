//! Token packing for efficient sequence construction

use crate::tokenization::TokenizedDocument;
use anyhow::Result;
use rayon::prelude::*;
use tracing::{debug, info};

#[derive(Debug, Clone)]
pub struct PackedSequence {
    pub tokens: Vec<u32>,
    pub document_ids: Vec<usize>,  // Track which documents contributed to each position
    pub sequence_id: usize,
}

pub fn pack_sequences(
    documents: Vec<TokenizedDocument>,
    sequence_length: usize,
    pack: bool,
) -> Result<Vec<PackedSequence>> {
    info!("Packing {} documents into sequences of length {}", documents.len(), sequence_length);
    
    if !pack {
        // Simple mode: each document becomes its own sequence (truncated/padded)
        return Ok(pack_simple(documents, sequence_length));
    }
    
    // Best-fit packing mode (like nanochat's BOS-aligned bestfit)
    Ok(pack_best_fit(documents, sequence_length))
}

fn pack_simple(documents: Vec<TokenizedDocument>, sequence_length: usize) -> Vec<PackedSequence> {
    documents
        .into_iter()
        .enumerate()
        .map(|(i, doc)| {
            let mut tokens = doc.tokens;
            tokens.truncate(sequence_length);
            tokens.resize(sequence_length, 0); // Pad with 0 (will be masked)
            
            PackedSequence {
                tokens,
                document_ids: vec![i; sequence_length],
                sequence_id: i,
            }
        })
        .collect()
}

fn pack_best_fit(documents: Vec<TokenizedDocument>, sequence_length: usize) -> Vec<PackedSequence> {
    // Sort documents by length descending for better packing
    let mut docs: Vec<_> = documents.into_iter().enumerate().collect();
    docs.sort_by_key(|(_, d)| std::cmp::Reverse(d.tokens.len()));
    
    let mut sequences = Vec::new();
    let mut current_seq = Vec::new();
    let mut current_doc_ids = Vec::new();
    let mut doc_offset = 0;
    let seq_capacity = sequence_length;
    
    for (doc_idx, doc) in docs {
        let doc_tokens = &doc.tokens;
        let doc_len = doc_tokens.len();
        
        if doc_len >= seq_capacity {
            // Document is longer than sequence - split it
            let mut remaining: &[u32] = doc_tokens;
            while !remaining.is_empty() {
                let take = std::cmp::min(remaining.len(), seq_capacity - current_seq.len());
                current_seq.extend_from_slice(&remaining[..take]);
                current_doc_ids.extend(std::iter::repeat(doc_offset).take(take));
                remaining = &remaining[take..];
                
                if current_seq.len() == seq_capacity {
                    sequences.push(PackedSequence {
                        tokens: std::mem::take(&mut current_seq),
                        document_ids: std::mem::take(&mut current_doc_ids),
                        sequence_id: sequences.len(),
                    });
                }
            }
        } else {
            // Try to fit in current sequence
            if current_seq.len() + doc_len <= seq_capacity {
                current_seq.extend_from_slice(doc_tokens);
                current_doc_ids.extend(std::iter::repeat(doc_offset).take(doc_len));
            } else {
                // Current sequence full, start new one
                if !current_seq.is_empty() {
                    // Pad current sequence
                    current_seq.resize(seq_capacity, 0);
                    current_doc_ids.resize(seq_capacity, usize::MAX);
                    sequences.push(PackedSequence {
                        tokens: std::mem::take(&mut current_seq),
                        document_ids: std::mem::take(&mut current_doc_ids),
                        sequence_id: sequences.len(),
                    });
                }
                // Add to new sequence
                current_seq.extend_from_slice(doc_tokens);
                current_doc_ids.extend(std::iter::repeat(doc_offset).take(doc_len));
            }
        }
        doc_offset += 1;
    }
    
    // Don't forget the last partial sequence
    if !current_seq.is_empty() {
        current_seq.resize(seq_capacity, 0);
        current_doc_ids.resize(seq_capacity, usize::MAX);
        sequences.push(PackedSequence {
            tokens: current_seq,
            document_ids: current_doc_ids,
            sequence_id: sequences.len(),
        });
    }
    
    info!("Packed into {} sequences", sequences.len());
    sequences
}

/// Creates attention mask from packed sequences (1 for real tokens, 0 for padding)
pub fn create_attention_mask(sequences: &[PackedSequence]) -> Vec<Vec<u8>> {
    sequences
        .iter()
        .map(|seq| {
            seq.document_ids
                .iter()
                .map(|&id| if id == usize::MAX { 0 } else { 1 })
                .collect()
        })
        .collect()
}

/// Creates document index mapping for loss masking (which doc each token belongs to)
pub fn create_doc_index(sequences: &[PackedSequence]) -> Vec<Vec<i32>> {
    sequences
        .iter()
        .map(|seq| {
            seq.document_ids
                .iter()
                .map(|&id| if id == usize::MAX { -1 } else { id as i32 })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenization::TokenizedDocument;
    
    #[test]
    fn test_pack_simple() {
        let docs = vec![
            TokenizedDocument {
                tokens: vec![1, 2, 3],
                language: "python".into(),
                language_confidence: 1.0,
                script: "Latin".into(),
                num_tokens: 3,
                hash: "h1".into(),
                source_url: None,
                license: None,
            },
            TokenizedDocument {
                tokens: vec![4, 5, 6, 7, 8],
                language: "python".into(),
                language_confidence: 1.0,
                script: "Latin".into(),
                num_tokens: 5,
                hash: "h2".into(),
                source_url: None,
                license: None,
            },
        ];
        
        let packed = pack_simple(docs, 8).unwrap();
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].tokens.len(), 8);
        assert_eq!(packed[1].tokens.len(), 8);
    }
    
    #[test]
    fn test_pack_best_fit() {
        let docs = vec![
            TokenizedDocument {
                tokens: vec![1, 2, 3],
                language: "python".into(),
                language_confidence: 1.0,
                script: "Latin".into(),
                num_tokens: 3,
                hash: "h1".into(),
                source_url: None,
                license: None,
            },
            TokenizedDocument {
                tokens: vec![4, 5],
                language: "python".into(),
                language_confidence: 1.0,
                script: "Latin".into(),
                num_tokens: 2,
                hash: "h2".into(),
                source_url: None,
                license: None,
            },
        ];
        
        let packed = pack_best_fit(docs, 8);
        assert_eq!(packed.len(), 1);
        assert_eq!(packed[0].tokens[..5], [1, 2, 3, 4, 5]);
    }
}