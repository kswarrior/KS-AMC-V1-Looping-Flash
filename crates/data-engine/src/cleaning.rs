//! Source code cleaning and normalization

use crate::config::CleaningConfig;
use crate::ingestion::RawDocument;
use anyhow::Result;
use rayon::prelude::*;
use regex::Regex;
use tree_sitter::{Language, Parser, Node};
use std::sync::OnceLock;

// Tree-sitter language handles
static PY_LANG: OnceLock<Language> = OnceLock::new();
static JS_LANG: OnceLock<Language> = OnceLock::new();
static TS_LANG: OnceLock<Language> = OnceLock::new();
static RS_LANG: OnceLock<Language> = OnceLock::new();
static GO_LANG: OnceLock<Language> = OnceLock::new();
static JAVA_LANG: OnceLock<Language> = OnceLock::new();
static CPP_LANG: OnceLock<Language> = OnceLock::new();
static C_LANG: OnceLock<Language> = OnceLock::new();

fn init_tree_sitter() {
    PY_LANG.get_or_init(|| tree_sitter_python::LANGUAGE.into());
    JS_LANG.get_or_init(|| tree_sitter_javascript::LANGUAGE.into());
    TS_LANG.get_or_init(|| tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into());
    RS_LANG.get_or_init(|| tree_sitter_rust::LANGUAGE.into());
    GO_LANG.get_or_init(|| tree_sitter_go::LANGUAGE.into());
    JAVA_LANG.get_or_init(|| tree_sitter_java::LANGUAGE.into());
    CPP_LANG.get_or_init(|| tree_sitter_cpp::LANGUAGE.into());
    C_LANG.get_or_init(|| tree_sitter_c::LANGUAGE.into());
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CleanedDocument {
    pub content: String,
    pub path: std::path::PathBuf,
    pub language: String,
    pub size_bytes: usize,
    pub hash: String,
    pub source_url: Option<String>,
    pub license: Option<String>,
    pub lines_removed: usize,
    pub chars_removed: usize,
}

pub fn clean(documents: Vec<RawDocument>, engine_config: &crate::DataEngineConfig) -> Result<Vec<CleanedDocument>> {
    init_tree_sitter();
    let config = CleaningConfig::default();
    
    let cleaned: Vec<CleanedDocument> = documents
        .into_par_iter()
        .filter_map(|doc| {
            match clean_document(doc, &config, &engine_config.languages) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!("Cleaning failed: {}", e);
                    None
                }
            }
        })
        .collect();
    
    Ok(cleaned)
}

fn clean_document(doc: RawDocument, config: &CleaningConfig, allowed_langs: &[String]) -> Result<CleanedDocument> {
    let original_chars = doc.content.len();
    let original_lines = doc.content.lines().count();
    
    let language = doc.language.clone().unwrap_or_else(|| "unknown".into());
    
    if !allowed_langs.is_empty() && !allowed_langs.contains(&language) {
        return Err(anyhow::anyhow!("Language not allowed: {}", language));
    }
    
    // For "text" language, skip tree-sitter parsing and just do basic cleaning
    let mut content = doc.content;
    
    if language == "text" {
        if config.normalize_whitespace {
            content = normalize_whitespace(&content, config.min_line_length, config.max_line_length);
        }
        
        let lines_removed = original_lines - content.lines().count();
        let chars_removed = original_chars.saturating_sub(content.len());
        let size_bytes = content.len();
        let hash = blake3::hash(content.as_bytes()).to_hex().to_string();
        
        return Ok(CleanedDocument {
            content,
            path: doc.path,
            language,
            size_bytes,
            hash,
            source_url: doc.source_url,
            license: doc.license,
            lines_removed,
            chars_removed,
        });
    }
    
    if config.remove_comments {
        content = remove_comments(&content, &language)?;
    }
    
    if config.normalize_whitespace {
        content = normalize_whitespace(&content, config.min_line_length, config.max_line_length);
    }
    
    if config.remove_boilerplate {
        content = remove_boilerplate(&content, &language)?;
    }
    
    let lines_removed = original_lines - content.lines().count();
    let chars_removed = original_chars.saturating_sub(content.len());
    let size_bytes = content.len();
    let hash = blake3::hash(content.as_bytes()).to_hex().to_string();
    
    Ok(CleanedDocument {
        content,
        path: doc.path,
        language,
        size_bytes,
        hash,
        source_url: doc.source_url,
        license: doc.license,
        lines_removed,
        chars_removed,
    })
}

fn remove_comments(content: &str, language: &str) -> Result<String> {
    let mut parser = create_parser(language)?;
    let tree = parser.parse(content, None).ok_or_else(|| anyhow::anyhow!("Parse failed"))?;
    let root = tree.root_node();
    
    let mut result = String::with_capacity(content.len());
    let mut last_end = 0;
    
    collect_comment_ranges(root, content.as_bytes(), &mut result, &mut last_end);
    result.push_str(&content[last_end..]);
    
    Ok(result)
}

fn collect_comment_ranges(node: Node, source: &[u8], result: &mut String, last_end: &mut usize) {
    let is_comment = matches!(
        node.kind(),
        "comment" | "line_comment" | "block_comment" | "doc_comment" | "comment_content"
    );
    
    if is_comment {
        let start = node.start_byte();
        let end = node.end_byte();
        if start > *last_end {
            result.push_str(std::str::from_utf8(&source[*last_end..start]).unwrap_or(""));
        }
        *last_end = end;
    } else {
        for child in node.children(&mut node.walk()) {
            collect_comment_ranges(child, source, result, last_end);
        }
    }
}

fn create_parser(language: &str) -> Result<Parser> {
    let mut parser = Parser::new();
    let lang = match language {
        "python" => PY_LANG.get().unwrap(),
        "javascript" => JS_LANG.get().unwrap(),
        "typescript" => TS_LANG.get().unwrap(),
        "rust" => RS_LANG.get().unwrap(),
        "go" => GO_LANG.get().unwrap(),
        "java" => JAVA_LANG.get().unwrap(),
        "cpp" | "c++" => CPP_LANG.get().unwrap(),
        "c" => C_LANG.get().unwrap(),
        _ => return Err(anyhow::anyhow!("Unsupported language: {}", language)),
    };
    parser.set_language(lang)?;
    Ok(parser)
}

fn normalize_whitespace(content: &str, min_line_len: usize, max_line_len: usize) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let mut result = Vec::new();
    let mut blank_count = 0;
    
    for line in lines {
        let trimmed = line.trim();
        
        if trimmed.is_empty() {
            blank_count += 1;
            if blank_count <= 2 {
                result.push(String::new());
            }
            continue;
        }
        
        blank_count = 0;
        
        if trimmed.len() < min_line_len {
            continue;
        }
        
        if trimmed.len() > max_line_len {
            let truncated: String = trimmed.chars().take(max_line_len).collect();
            result.push(truncated);
        } else {
            result.push(trimmed.to_string());
        }
    }
    
    result.join("\n")
}

fn remove_boilerplate(content: &str, language: &str) -> Result<String> {
    let patterns = get_boilerplate_patterns(language);
    let mut result = content.to_string();
    
    for pattern in patterns {
        let re = Regex::new(&pattern)?;
        result = re.replace_all(&result, "").to_string();
    }
    
    Ok(result)
}

fn get_boilerplate_patterns(language: &str) -> Vec<&'static str> {
    match language {
        "python" => vec![
            r#"^#.*coding[:=]\s*utf-8\s*$"#,
            r#"^#!/usr/bin/env python"#,
            r#"^from __future__ import"#,
        ],
        "javascript" | "typescript" => vec![
            r#"^// @ts-check"#,
            r#"^// @flow"#,
            r#"^'use strict';?$"#,
        ],
        "rust" => vec![
            r#"^#\[allow\(.*\)\]"#,
            r#"^//!.*$"#,
            r#"^///.*$"#,
        ],
        "go" => vec![
            r#"^// Code generated .* DO NOT EDIT\.$"#,
        ],
        "java" => vec![
            r#"^// Generated by"#,
        ],
        _ => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingestion::RawDocument;
    use std::path::PathBuf;
    
    #[test]
    fn test_normalize_whitespace() {
        let input = "line1\n\n\n\nline2\n   \nline3";
        let result = normalize_whitespace(input, 1, 100);
        assert_eq!(result, "line1\n\nline2\nline3");
    }
    
    #[test]
    fn test_remove_boilerplate_python() {
        let input = "#!/usr/bin/env python\n# -*- coding: utf-8 -*-\nprint('hello')";
        let result = remove_boilerplate(input, "python").unwrap();
        assert!(result.contains("print('hello')"));
        assert!(!result.contains("#!/usr/bin/env python"));
    }
}