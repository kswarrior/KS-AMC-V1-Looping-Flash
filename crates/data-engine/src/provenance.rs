//! Provenance and license metadata tracking

use crate::config::ProvenanceConfig;
use crate::language_id::LanguageIdentifiedDocument;
use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use tracing::info;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentProvenance {
    pub hash: String,
    pub path: String,
    pub language: String,
    pub language_confidence: f64,
    pub script: String,
    pub size_bytes: usize,
    pub num_tokens: Option<usize>,
    pub source_url: Option<String>,
    pub license: Option<String>,
    pub license_spdx: Option<String>,
    pub lines_removed: usize,
    pub chars_removed: usize,
    pub shard_id: Option<usize>,
    pub sequence_ids: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub version: u32,
    pub created_at: String,
    pub total_documents: usize,
    pub total_tokens: usize,
    pub vocab_size: usize,
    pub sequence_length: usize,
    pub num_shards: usize,
    pub languages: HashMap<String, LanguageStats>,
    pub licenses: HashMap<String, usize>,
    pub documents: Vec<DocumentProvenance>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageStats {
    pub document_count: usize,
    pub token_count: usize,
    pub byte_count: usize,
}

pub fn write_manifest(
    documents: &[LanguageIdentifiedDocument],
    engine_config: &crate::DataEngineConfig,
    shard_assignments: &HashMap<String, (usize, Vec<usize>)>, // hash -> (shard_id, sequence_ids)
) -> Result<()> {
    let config = ProvenanceConfig::default();
    
    info!("Writing provenance manifest to {}", config.output_path.display());
    
    let mut lang_stats: HashMap<String, LanguageStats> = HashMap::new();
    let mut license_counts: HashMap<String, usize> = HashMap::new();
    let mut provenances = Vec::new();
    let mut total_tokens = 0;
    
    for doc in documents {
        let (shard_id, sequence_ids) = shard_assignments
            .get(&doc.hash)
            .cloned()
            .unwrap_or((0, vec![]));
        
        let license_key = doc.license.clone().unwrap_or_else(|| "unknown".into());
        *license_counts.entry(license_key).or_insert(0) += 1;
        
        let stats = lang_stats.entry(doc.language.clone()).or_insert(LanguageStats {
            document_count: 0,
            token_count: 0,
            byte_count: 0,
        });
        stats.document_count += 1;
        stats.byte_count += doc.size_bytes;
        
        provenances.push(DocumentProvenance {
            hash: doc.hash.clone(),
            path: doc.path.to_string_lossy().to_string(),
            language: doc.language.clone(),
            language_confidence: doc.language_confidence,
            script: doc.script.clone(),
            size_bytes: doc.size_bytes,
            num_tokens: None, // Will be filled after tokenization
            source_url: doc.source_url.clone(),
            license: doc.license.clone(),
            license_spdx: None,
            lines_removed: doc.lines_removed,
            chars_removed: doc.chars_removed,
            shard_id: Some(shard_id),
            sequence_ids,
        });
    }
    
    // Calculate total tokens from sequence lengths
    for prov in &provenances {
        total_tokens += prov.sequence_ids.len() * engine_config.sequence_length;
    }
    
    let manifest = DatasetManifest {
        version: 1,
        created_at: Utc::now().to_rfc3339(),
        total_documents: documents.len(),
        total_tokens,
        vocab_size: engine_config.vocab_size,
        sequence_length: engine_config.sequence_length,
        num_shards: engine_config.num_shards,
        languages: lang_stats,
        licenses: license_counts,
        documents: provenances,
    };
    
    let file = File::create(&config.output_path)?;
    let mut writer = BufWriter::new(file);
    
    // Write as JSONL (one document per line) for streaming reads
    writeln!(writer, "{}", serde_json::to_string(&manifest)?)?;
    writer.flush()?;
    
    info!("Manifest written: {} documents, {} tokens", manifest.total_documents, manifest.total_tokens);
    Ok(())
}

pub fn write_manifest_jsonl(
    documents: &[LanguageIdentifiedDocument],
    engine_config: &crate::DataEngineConfig,
    shard_assignments: &HashMap<String, (usize, Vec<usize>)>,
) -> Result<()> {
    let config = ProvenanceConfig::default();
    let jsonl_path = config.output_path.with_extension("jsonl");
    
    info!("Writing JSONL manifest to {}", jsonl_path.display());
    
    let file = File::create(&jsonl_path)?;
    let mut writer = BufWriter::new(file);
    
    for doc in documents {
        let (shard_id, sequence_ids) = shard_assignments
            .get(&doc.hash)
            .cloned()
            .unwrap_or((0, vec![]));
        
        let prov = DocumentProvenance {
            hash: doc.hash.clone(),
            path: doc.path.to_string_lossy().to_string(),
            language: doc.language.clone(),
            language_confidence: doc.language_confidence,
            script: doc.script.clone(),
            size_bytes: doc.size_bytes,
            num_tokens: Some(sequence_ids.len() * engine_config.sequence_length),
            source_url: doc.source_url.clone(),
            license: doc.license.clone(),
            license_spdx: None,
            lines_removed: doc.lines_removed,
            chars_removed: doc.chars_removed,
            shard_id: Some(shard_id),
            sequence_ids,
        };
        
        writeln!(writer, "{}", serde_json::to_string(&prov)?)?;
    }
    
    writer.flush()?;
    Ok(())
}

pub fn read_manifest(path: &Path) -> Result<DatasetManifest> {
    let file = File::open(path)?;
    let reader = std::io::BufReader::new(file);
    let manifest: DatasetManifest = serde_json::from_reader(reader)?;
    Ok(manifest)
}

pub fn read_manifest_jsonl(path: &Path) -> Result<Vec<DocumentProvenance>> {
    let file = File::open(path)?;
    let reader = std::io::BufReader::new(file);
    let mut provenances = Vec::new();
    
    for line in std::io::BufRead::lines(reader) {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let prov: DocumentProvenance = serde_json::from_str(&line)?;
        provenances.push(prov);
    }
    
    Ok(provenances)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::language_id::LanguageIdentifiedDocument;
    use std::path::PathBuf;
    use std::collections::HashMap;
    
    #[test]
    fn test_manifest_serialization() {
        let prov = DocumentProvenance {
            hash: "abc123".into(),
            path: "test.py".into(),
            language: "python".into(),
            language_confidence: 0.95,
            script: "Latin".into(),
            size_bytes: 100,
            num_tokens: Some(512),
            source_url: None,
            license: Some("MIT".into()),
            license_spdx: Some("MIT".into()),
            lines_removed: 0,
            chars_removed: 0,
            shard_id: Some(0),
            sequence_ids: vec![0, 1, 2],
        };
        
        let json = serde_json::to_string(&prov).unwrap();
        let parsed: DocumentProvenance = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.hash, "abc123");
        assert_eq!(parsed.license, Some("MIT".into()));
    }
}