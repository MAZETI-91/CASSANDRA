//! The Rust port of `continual_learning/memory/lexical_scorer.py`.
//!
//! Zero-unsafe, deterministic, panic-free implementation of CASSANDRA's
//! lexical overlap and batch candidate scoring hot path.

#![forbid(unsafe_code)]

use std::collections::HashSet;

#[inline]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

#[inline]
fn round_4(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let rounded = (value * 10_000.0).round_ties_even() / 10_000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

#[inline]
fn is_token_char(c: char) -> bool {
    c.is_ascii_lowercase() || c.is_ascii_digit() || c == '\u{017f}'
}

fn extract_tokens_from_field(field: &str, out: &mut HashSet<String>, scratch: &mut String) {
    if field.is_empty() {
        return;
    }

    if field.is_ascii() {
        scratch.clear();
        for &b in field.as_bytes() {
            let lb = b.to_ascii_lowercase();
            if lb.is_ascii_lowercase() || lb.is_ascii_digit() {
                scratch.push(lb as char);
            } else if scratch.len() >= 2 {
                if !out.contains(scratch.as_str()) {
                    out.insert(scratch.clone());
                }
                scratch.clear();
            } else if !scratch.is_empty() {
                scratch.clear();
            }
        }
        if scratch.len() >= 2 && !out.contains(scratch.as_str()) {
            out.insert(scratch.clone());
        }
        scratch.clear();
        return;
    }

    scratch.clear();
    let mut char_len = 0usize;
    for ch in field.chars() {
        for lc in ch.to_lowercase() {
            if is_token_char(lc) {
                scratch.push(lc);
                char_len += 1;
            } else {
                if char_len >= 2 && !out.contains(scratch.as_str()) {
                    out.insert(scratch.clone());
                }
                scratch.clear();
                char_len = 0;
            }
        }
    }
    if char_len >= 2 && !out.contains(scratch.as_str()) {
        out.insert(scratch.clone());
    }
    scratch.clear();
}

struct ScratchBuffers {
    item_tokens: HashSet<String>,
    long_tokens: Vec<String>,
    scratch: String,
}

impl ScratchBuffers {
    fn with_capacity(tokens_cap: usize, scratch_cap: usize) -> Self {
        Self {
            item_tokens: HashSet::with_capacity(tokens_cap),
            long_tokens: Vec::with_capacity(tokens_cap),
            scratch: String::with_capacity(scratch_cap),
        }
    }
}

fn score_lexical_with_buffers(
    query_tokens: &[String],
    query_char_lens: &[usize],
    denom: f64,
    fields: (&str, &str, &str),
    bufs: &mut ScratchBuffers,
) -> f64 {
    if query_tokens.is_empty() {
        return 0.0;
    }

    let (category, memory_key, memory_value) = fields;
    bufs.item_tokens.clear();
    extract_tokens_from_field(category, &mut bufs.item_tokens, &mut bufs.scratch);
    extract_tokens_from_field(memory_key, &mut bufs.item_tokens, &mut bufs.scratch);
    extract_tokens_from_field(memory_value, &mut bufs.item_tokens, &mut bufs.scratch);

    if bufs.item_tokens.is_empty() {
        return 0.0;
    }

    bufs.long_tokens.clear();
    let mut long_tokens_built = false;

    let mut hits = 0.0_f64;
    for (qt, &qt_len) in query_tokens.iter().zip(query_char_lens.iter()) {
        if bufs.item_tokens.contains(qt.as_str()) {
            hits += 1.0;
        } else if qt_len >= 4 {
            if !long_tokens_built {
                for tok in bufs.item_tokens.iter() {
                    if tok.chars().count() >= 4 {
                        bufs.long_tokens.push(tok.clone());
                    }
                }
                long_tokens_built = true;
            }
            if bufs
                .long_tokens
                .iter()
                .any(|it| it.starts_with(qt.as_str()) || qt.starts_with(it.as_str()))
            {
                hits += 0.65;
            }
        }
    }

    if hits <= 0.0 {
        return 0.0;
    }

    let coverage = hits / denom;
    py_min(1.0, round_4(coverage))
}

/// Port of `lexical_overlap_score_fields` (`continual_learning/memory/lexical_scorer.py:23`).
pub fn lexical_overlap_score_fields(
    query_tokens: Vec<String>,
    category: String,
    memory_key: String,
    memory_value: String,
) -> Result<f64, String> {
    if query_tokens.is_empty() {
        return Ok(0.0);
    }
    let query_char_lens: Vec<usize> = query_tokens.iter().map(|t| t.chars().count()).collect();
    let denom = py_max(1.0, py_min(query_tokens.len() as f64, 4.0));
    let mut bufs = ScratchBuffers::with_capacity(24, 32);

    Ok(score_lexical_with_buffers(
        &query_tokens,
        &query_char_lens,
        denom,
        (&category, &memory_key, &memory_value),
        &mut bufs,
    ))
}

/// Port of `score_candidates_batch` (`continual_learning/memory/lexical_scorer.py:60`).
pub fn score_candidates_batch(
    query_tokens: Vec<String>,
    target_categories: Vec<String>,
    categories: Vec<String>,
    memory_keys: Vec<String>,
    memory_values: Vec<String>,
    existing_scores: Vec<f64>,
) -> Result<Vec<f64>, String> {
    let n = categories.len();
    if memory_keys.len() != n || memory_values.len() != n || existing_scores.len() != n {
        return Err(
            "ValueError: categories, memory_keys, memory_values, and existing_scores must have equal length."
                .to_string(),
        );
    }

    if n == 0 {
        return Ok(Vec::new());
    }

    let cat_set: HashSet<&str> = target_categories.iter().map(String::as_str).collect();
    let query_char_lens: Vec<usize> = query_tokens.iter().map(|t| t.chars().count()).collect();
    let denom = py_max(1.0, py_min(query_tokens.len() as f64, 4.0));

    let mut results = Vec::with_capacity(n);
    let mut bufs = ScratchBuffers::with_capacity(32, 48);

    for i in 0..n {
        let category = categories[i].as_str();
        let lex_score = score_lexical_with_buffers(
            &query_tokens,
            &query_char_lens,
            denom,
            (category, memory_keys[i].as_str(), memory_values[i].as_str()),
            &mut bufs,
        );

        let cat_score = if cat_set.contains(category) {
            0.52_f64
        } else {
            0.0_f64
        };
        let existing = existing_scores[i];

        if existing >= 0.0 {
            let bonus = if cat_score > 0.0 { 0.15_f64 } else { 0.0_f64 };
            let boosted = py_min(1.0, py_max(existing, lex_score) + bonus);
            results.push(round_4(boosted));
        } else {
            let mut combined = py_max(lex_score, cat_score);
            if lex_score > 0.0 && cat_score > 0.0 {
                combined = py_min(1.0, lex_score + 0.20);
            }
            if combined > 0.0 {
                results.push(round_4(combined));
            } else {
                results.push(0.0);
            }
        }
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_query_returns_zero() {
        let score = lexical_overlap_score_fields(
            vec![],
            "project".into(),
            "project.alpha".into(),
            "Membangun aplikasi Python".into(),
        )
        .expect("should succeed");
        assert_eq!(score, 0.0);
    }

    #[test]
    fn exact_and_prefix_matching_indonesian() {
        let score = lexical_overlap_score_fields(
            vec!["proyek".into(), "skripsi".into(), "kampus".into()],
            "education".into(),
            "education.thesis".into(),
            "Menyusun skripsiku di kampus tercinta".into(),
        )
        .expect("should succeed");
        // "kampus" exact (1.0) + "skripsi" prefix of "skripsiku" (0.65) = 1.65 / 3.0 = 0.55
        assert_eq!(score, 0.55);
    }

    #[test]
    fn unicode_and_emoji_handled_safely() {
        let score = lexical_overlap_score_fields(
            vec!["kopi".into(), "pagi".into()],
            "routine".into(),
            "routine.café".into(),
            "Minum kopi ☕ setiap pagi di kafe!".into(),
        )
        .expect("should succeed");
        assert_eq!(score, 1.0);
    }

    #[test]
    fn batch_scoring_combines_fts_and_category_boosts() {
        let scores = score_candidates_batch(
            vec!["proyek".into(), "rust".into()],
            vec!["project".into()],
            vec!["project".into(), "work".into(), "routine".into()],
            vec!["p.1".into(), "w.1".into(), "r.1".into()],
            vec![
                "Proyek Rust lokal".into(),
                "Rapat tim harian".into(),
                "Olahraga pagi".into(),
            ],
            vec![0.80, -1.0, 0.60],
        )
        .expect("batch should succeed");

        assert_eq!(scores.len(), 3);
        assert_eq!(scores[0], 1.0); // max(0.80, 1.0) + 0.15 clamped to 1.0
        assert_eq!(scores[1], 0.0); // no lexical match, no category match, no fts
        assert_eq!(scores[2], 0.6); // existing FTS score kept
    }

    #[test]
    fn batch_length_mismatch_returns_value_error() {
        let err = score_candidates_batch(
            vec!["proyek".into()],
            vec![],
            vec!["project".into()],
            vec![],
            vec!["val".into()],
            vec![-1.0],
        )
        .expect_err("should fail on mismatched lengths");
        assert!(err.starts_with("ValueError:"));
    }
}
