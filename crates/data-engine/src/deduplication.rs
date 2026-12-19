//! Exact and near-duplicate removal using MinHash LSH

use crate::cleaning::CleanedDocument;
use crate::config::DedupConfig;
use anyhow::Result;
use blake3;
use probabilistic_collections::bloom::BloomFilter;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tracing::{debug, info};

pub fn exact_dedup(documents: &[CleanedDocument]) -> Result<Vec<CleanedDocument>> {
    info!("Starting exact deduplication on {} documents", documents.len());
    
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    
    for doc in documents {
        if seen.insert(doc.hash.clone()) {
            unique.push(doc.clone());
        }
    }
    
    info!("Exact dedup: {} -> {} documents", documents.len(), unique.len());
    Ok(unique)
}

pub fn minhash_dedup(documents: &[CleanedDocument], _engine_config: &crate::DataEngineConfig) -> Result<Vec<CleanedDocument>> {
    info!("Starting MinHash LSH deduplication on {} documents", documents.len());
    
    let config = DedupConfig::default();
    
    // Generate MinHash signatures for all documents
    let signatures: Vec<_> = documents
        .par_iter()
        .map(|doc| {
            let sig = minhash_signature(&doc.content, config.minhash_num_hashes);
            (doc.hash.clone(), sig)
        })
        .collect();
    
    // Build LSH buckets
    let buckets = build_lsh_buckets(&signatures, config.minhash_bands, config.minhash_rows_per_band);
    
    // Find candidate pairs
    let candidate_pairs = find_candidate_pairs(&buckets);
    
    // Verify candidates with Jaccard similarity
    let to_remove = verify_candidates(documents, &signatures, candidate_pairs, config.minhash_threshold);
    
    let mut unique = Vec::new();
    let remove_set: HashSet<_> = to_remove.into_iter().collect();
    
    for doc in documents {
        if !remove_set.contains(&doc.hash) {
            unique.push(doc.clone());
        }
    }
    
    info!("MinHash dedup: {} -> {} documents", documents.len(), unique.len());
    Ok(unique)
}

fn minhash_signature(text: &str, num_hashes: usize) -> Vec<u64> {
    // Use n-grams (shingles) for MinHash
    let shingles: Vec<u64> = text
        .as_bytes()
        .windows(5)
        .map(|w| {
            let mut hasher = blake3::Hasher::new();
            hasher.update(w);
            u64::from_le_bytes(hasher.finalize().as_bytes()[0..8].try_into().unwrap())
        })
        .collect();
    
    if shingles.is_empty() {
        return vec![0; num_hashes];
    }
    
    // Generate random hash functions (a*x + b) mod prime
    const PRIME: u64 = 18446744073709551557; // 2^64 - 59
    let mut rng = ChaCha8Rng::seed_from_u64(0xDEADBEEF);
    let hash_fns: Vec<(u64, u64)> = (0..num_hashes)
        .map(|_| (rng.gen_range(1..PRIME), rng.gen_range(0..PRIME)))
        .collect();
    
    let mut signature = vec![u64::MAX; num_hashes];
    
    for shingle in shingles {
        for (i, (a, b)) in hash_fns.iter().enumerate() {
            let hash = (a.wrapping_mul(shingle).wrapping_add(*b)) % PRIME;
            if hash < signature[i] {
                signature[i] = hash;
            }
        }
    }
    
    signature
}

fn build_lsh_buckets(
    signatures: &[(String, Vec<u64>)],
    bands: usize,
    rows_per_band: usize,
) -> HashMap<Vec<u64>, Vec<String>> {
    let mut buckets = HashMap::new();
    
    for (doc_hash, sig) in signatures {
        for band_idx in 0..bands {
            let start = band_idx * rows_per_band;
            let end = start + rows_per_band;
            if end <= sig.len() {
                let band_key = sig[start..end].to_vec();
                buckets.entry(band_key).or_insert_with(Vec::new).push(doc_hash.clone());
            }
        }
    }
    
    buckets
}

fn find_candidate_pairs(buckets: &HashMap<Vec<u64>, Vec<String>>) -> HashSet<(String, String)> {
    let mut pairs = HashSet::new();
    
    for doc_hashes in buckets.values() {
        if doc_hashes.len() > 1 {
            for i in 0..doc_hashes.len() {
                for j in (i + 1)..doc_hashes.len() {
                    let a = doc_hashes[i].clone();
                    let b = doc_hashes[j].clone();
                    if a < b {
                        pairs.insert((a, b));
                    } else {
                        pairs.insert((b, a));
                    }
                }
            }
        }
    }
    
    pairs
}

fn verify_candidates(
    documents: &[CleanedDocument],
    signatures: &[(String, Vec<u64>)],
    candidates: HashSet<(String, String)>,
    threshold: f64,
) -> Vec<String> {
    let doc_map: HashMap<_, _> = documents.iter().map(|d| (d.hash.clone(), d)).collect();
    let sig_map: HashMap<_, _> = signatures.iter().cloned().collect();
    
    let mut to_remove = HashSet::new();
    
    for (a_hash, b_hash) in candidates {
        if to_remove.contains(&a_hash) || to_remove.contains(&b_hash) {
            continue;
        }
        
        let Some(a_sig) = sig_map.get(&a_hash) else { continue };
        let Some(b_sig) = sig_map.get(&b_hash) else { continue };
        
        let jaccard = estimate_jaccard(a_sig, b_sig);
        
        if jaccard >= threshold {
            // Remove the shorter document (keep the longer one)
            let a_doc = doc_map.get(&a_hash);
            let b_doc = doc_map.get(&b_hash);
            
            if let (Some(a), Some(b)) = (a_doc, b_doc) {
                if a.content.len() >= b.content.len() {
                    to_remove.insert(b_hash);
                } else {
                    to_remove.insert(a_hash);
                }
            }
        }
    }
    
    to_remove.into_iter().collect()
}

fn estimate_jaccard(sig_a: &[u64], sig_b: &[u64]) -> f64 {
    let matches = sig_a.iter().zip(sig_b.iter()).filter(|(a, b)| a == b).count();
    matches as f64 / sig_a.len() as f64
}

// Bloom filter for fast exact duplicate detection at scale
pub struct DocumentBloomFilter {
    filter: parking_lot::Mutex<BloomFilter<Vec<u8>>>,
}

impl DocumentBloomFilter {
    pub fn new(expected_items: usize, false_positive_rate: f64) -> Self {
        Self {
            filter: parking_lot::Mutex::new(BloomFilter::new(expected_items, false_positive_rate)),
        }
    }
    
    pub fn might_contain(&self, hash: &str) -> bool {
        self.filter.lock().contains(hash.as_bytes())
    }
    
    pub fn insert(&self, hash: &str) {
        self.filter.lock().insert(hash.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cleaning::CleanedDocument;
    use std::path::PathBuf;
    
    #[test]
    fn test_minhash_signature() {
        let text = "def hello():\n    print('world')\n";
        let sig = minhash_signature(text, 64);
        assert_eq!(sig.len(), 64);
        assert!(sig.iter().any(|&x| x != u64::MAX));
    }
    
    #[test]
    fn test_exact_dedup() {
        let doc1 = CleanedDocument {
            content: "print('hello')".into(),
            path: PathBuf::from("a.py"),
            language: "python".into(),
            size_bytes: 14,
            hash: "hash1".into(),
            source_url: None,
            license: None,
            lines_removed: 0,
            chars_removed: 0,
        };
        
        let doc2 = CleanedDocument {
            content: "print('hello')".into(),
            path: PathBuf::from("b.py"),
            language: "python".into(),
            size_bytes: 14,
            hash: "hash1".into(),
            source_url: None,
            license: None,
            lines_removed: 0,
            chars_removed: 0,
        };
        
        let result = exact_dedup(vec![doc1, doc2]).unwrap();
        assert_eq!(result.len(), 1);
    }
}