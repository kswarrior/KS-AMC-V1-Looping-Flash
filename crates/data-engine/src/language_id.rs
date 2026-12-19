//! Language identification for source code and documentation

use crate::cleaning::CleanedDocument;
use anyhow::Result;
use whatlang::{detect_lang, Lang, Script};
use rayon::prelude::*;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LanguageIdentifiedDocument {
    pub content: String,
    pub path: std::path::PathBuf,
    pub language: String,
    pub language_confidence: f64,
    pub script: String,
    pub size_bytes: usize,
    pub hash: String,
    pub source_url: Option<String>,
    pub license: Option<String>,
    pub lines_removed: usize,
    pub chars_removed: usize,
}

pub fn identify(documents: Vec<CleanedDocument>, engine_config: &crate::DataEngineConfig) -> Result<Vec<LanguageIdentifiedDocument>> {
    info!("Identifying languages for {} documents", documents.len());
    
    let allowed: std::collections::HashSet<_> = engine_config.languages.iter().cloned().collect();
    
    let identified: Vec<LanguageIdentifiedDocument> = documents
        .into_par_iter()
        .filter_map(|doc| {
            match identify_document(doc, &allowed) {
                Ok(d) => Some(d),
                Err(e) => {
                    tracing::warn!("Language ID failed: {}", e);
                    None
                }
            }
        })
        .collect();
    
    info!("Language identification complete: {} documents", identified.len());
    Ok(identified)
}

fn identify_document(doc: CleanedDocument, allowed: &std::collections::HashSet<String>) -> Result<LanguageIdentifiedDocument> {
    // First try extension-based detection (more reliable for code)
    let ext_lang = detect_by_extension(&doc.path);
    
    // Then use whatlang for content-based detection
    let content_lang = detect_by_content(&doc.content);
    
    // Combine both signals
    let (language, confidence) = combine_detections(ext_lang, content_lang);
    
    // Filter by allowed languages
    if !allowed.is_empty() && !allowed.contains(&language) {
        return Err(anyhow::anyhow!("Language {} not in allowed list", language));
    }
    
    let script = detect_script(&doc.content);
    
    Ok(LanguageIdentifiedDocument {
        content: doc.content,
        path: doc.path,
        language,
        language_confidence: confidence,
        script,
        size_bytes: doc.size_bytes,
        hash: doc.hash,
        source_url: doc.source_url,
        license: doc.license,
        lines_removed: doc.lines_removed,
        chars_removed: doc.chars_removed,
    })
}

fn detect_by_extension(path: &std::path::Path) -> Option<String> {
    let ext = path.extension()?.to_string_lossy().to_lowercase();
    let lang = match ext.as_str() {
        "py" | "pyw" | "pyi" => "python",
        "js" | "jsx" | "mjs" | "cjs" => "javascript",
        "ts" | "tsx" => "typescript",
        "rs" => "rust",
        "go" => "go",
        "java" => "java",
        "cpp" | "cc" | "cxx" | "c++" | "hpp" | "hh" | "hxx" => "cpp",
        "c" | "h" => "c",
        "cs" => "csharp",
        "rb" => "ruby",
        "php" => "php",
        "swift" => "swift",
        "kt" | "kts" => "kotlin",
        "scala" => "scala",
        "r" => "r",
        "m" => "matlab",
        "jl" => "julia",
        "lua" => "lua",
        "pl" | "pm" => "perl",
        "sh" | "bash" | "zsh" => "shell",
        "ps1" => "powershell",
        "sql" => "sql",
        "html" | "htm" => "html",
        "css" => "css",
        "scss" | "sass" => "scss",
        "json" => "json",
        "yaml" | "yml" => "yaml",
        "toml" => "toml",
        "xml" => "xml",
        "md" | "markdown" => "markdown",
        "rst" => "rst",
        "txt" => "text",
        _ => return None,
    };
    Some(lang.to_string())
}

fn detect_by_content(content: &str) -> Option<(String, f64)> {
    // Sample first 10KB for detection
    let sample: String = content.chars().take(10000).collect();
    
    if sample.trim().is_empty() {
        return None;
    }
    
    if let Some(info) = detect_lang(&sample) {
        let lang = lang_to_string(info.lang());
        let confidence = 0.7; // whatlang doesn't give confidence, use heuristic
        Some((lang, confidence))
    } else {
        None
    }
}

fn lang_to_string(lang: Lang) -> String {
    match lang {
        Lang::Eng => "english",
        Lang::Py => "python",
        Lang::Js => "javascript",
        Lang::Ts => "typescript",
        Lang::Rs => "rust",
        Lang::Go => "go",
        Lang::Java => "java",
        Lang::Cpp => "cpp",
        Lang::C => "c",
        Lang::Cs => "csharp",
        Lang::Rb => "ruby",
        Lang::Php => "php",
        Lang::Swift => "swift",
        Lang::Kt => "kotlin",
        Lang::Scala => "scala",
        Lang::R => "r",
        Lang::Jl => "julia",
        Lang::Lua => "lua",
        Lang::Pl => "perl",
        _ => "unknown",
    }.to_string()
}

fn combine_detections(ext: Option<String>, content: Option<(String, f64)>) -> (String, f64) {
    match (ext, content) {
        (Some(e), Some((c, conf))) if e == c => (e, 0.95),
        (Some(e), Some((c, conf))) => {
            // Prefer extension for code files
            if is_code_language(&e) { (e, 0.9) } else { (c, conf) }
        }
        (Some(e), None) => (e, 0.85),
        (None, Some((c, conf))) => (c, conf),
        (None, None) => ("unknown".into(), 0.0),
    }
}

fn is_code_language(lang: &str) -> bool {
    matches!(lang, 
        "python" | "javascript" | "typescript" | "rust" | "go" | "java" |
        "cpp" | "c" | "csharp" | "ruby" | "php" | "swift" | "kotlin" |
        "scala" | "r" | "julia" | "lua" | "perl" | "shell" | "powershell" |
        "sql" | "html" | "css" | "scss" | "json" | "yaml" | "toml" | "xml"
    )
}

fn detect_script(content: &str) -> String {
    // Check what script the content uses
    let has_latin = content.chars().any(|c| c.is_ascii_alphabetic());
    let has_cyrillic = content.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c));
    let has_cjk = content.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
    let has_arabic = content.chars().any(|c| ('\u{0600}'..='\u{06FF}').contains(&c));
    
    match (has_latin, has_cyrillic, has_cjk, has_arabic) {
        (true, false, false, false) => "Latin".into(),
        (false, true, false, false) => "Cyrillic".into(),
        (false, false, true, false) => "Han".into(),
        (false, false, false, true) => "Arabic".into(),
        (true, true, false, false) => "Latin+Cyrillic".into(),
        (true, false, true, false) => "Latin+Han".into(),
        _ => "Mixed".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cleaning::CleanedDocument;
    use std::path::PathBuf;
    
    #[test]
    fn test_detect_by_extension() {
        assert_eq!(detect_by_extension(PathBuf::from("test.py").as_path()), Some("python".into()));
        assert_eq!(detect_by_extension(PathBuf::from("test.rs").as_path()), Some("rust".into()));
        assert_eq!(detect_by_extension(PathBuf::from("test.unknown").as_path()), None);
    }
    
    #[test]
    fn test_is_code_language() {
        assert!(is_code_language("python"));
        assert!(is_code_language("rust"));
        assert!(!is_code_language("english"));
        assert!(!is_code_language("french"));
    }
}