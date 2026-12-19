//! Document ingestion from various sources

use crate::config::IngestionConfig;
use anyhow::{Context, Result};
use ignore::WalkBuilder;
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use tracing::{debug, info, warn};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RawDocument {
    pub content: String,
    pub path: PathBuf,
    pub language: Option<String>,
    pub size_bytes: usize,
    pub hash: String,
    pub source_url: Option<String>,
    pub license: Option<String>,
}

pub fn ingest(config: &crate::DataEngineConfig) -> Result<Vec<RawDocument>> {
    let ingestion_config = IngestionConfig::default();
    let mut all_files = Vec::new();
    
    for input_path in &config.input_paths {
        if input_path.is_file() {
            if should_process_file(input_path, &ingestion_config) {
                all_files.push(input_path.clone());
            }
        } else if input_path.is_dir() {
            let walker = WalkBuilder::new(input_path)
                .hidden(false)
                .git_ignore(true)
                .build();
            
            for entry in walker {
                let entry = entry?;
                let path = entry.path();
                if path.is_file() && should_process_file(path, &ingestion_config) {
                    all_files.push(path.to_path_buf());
                }
            }
        }
    }
    
    info!("Found {} files to process", all_files.len());
    
    let documents: Vec<RawDocument> = all_files
        .par_iter()
        .filter_map(|path| {
            match read_file(path, &ingestion_config) {
                Ok(doc) => Some(doc),
                Err(e) => {
                    warn!("Failed to read {}: {}", path.display(), e);
                    None
                }
            }
        })
        .collect();
    
    Ok(documents)
}

fn should_process_file(path: &Path, config: &IngestionConfig) -> bool {
    if let Some(ext) = path.extension() {
        let ext_str = ext.to_string_lossy().to_lowercase();
        if !config.file_extensions.contains(&ext_str) {
            return false;
        }
    } else {
        return false;
    }
    
    if let Ok(metadata) = fs::metadata(path) {
        let size_mb = metadata.len() as usize / (1024 * 1024);
        if size_mb > config.max_file_size_mb {
            return false;
        }
    }
    
    true
}

fn read_file(path: &Path, config: &IngestionConfig) -> Result<RawDocument> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("Reading file {}", path.display()))?;
    
    let size_bytes = content.len();
    let hash = blake3::hash(content.as_bytes()).to_hex().to_string();
    
    let language = detect_language_from_extension(path);
    
    Ok(RawDocument {
        content,
        path: path.to_path_buf(),
        language,
        size_bytes,
        hash,
        source_url: None,
        license: None,
    })
}

fn detect_language_from_extension(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_string_lossy().to_lowercase();
    let lang = match ext.as_str() {
        "py" => "python",
        "js" | "jsx" | "mjs" | "cjs" => "javascript",
        "ts" | "tsx" => "typescript",
        "rs" => "rust",
        "go" => "go",
        "java" => "java",
        "cpp" | "cc" | "cxx" | "c++" | "hpp" | "hh" => "cpp",
        "c" | "h" => "c",
        "md" | "markdown" => "markdown",
        "txt" => "text",
        "rst" => "rst",
        _ => return None,
    };
    Some(lang.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;
    
    #[test]
    fn test_read_python_file() {
        let mut f = NamedTempFile::new().unwrap();
        writeln!(f, "def hello():\n    print('world')").unwrap();
        let path = f.path().to_path_buf();
        
        let config = IngestionConfig::default();
        let doc = read_file(&path, &config).unwrap();
        
        assert!(doc.content.contains("def hello"));
        assert_eq!(doc.language, Some("python".to_string()));
    }
}