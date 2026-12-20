//! German text front end of the tiny-voca German speech models (apptor-tiny-tts), ported from the
//! Apache-2.0 reference implementation: text -> normalized words -> phones -> model tokens.

pub mod g2p;
mod math;
pub mod normalize;
pub mod numbers;
pub(crate) mod re;
pub mod tokens;

use std::collections::HashMap;

use g2p::G2p;
use normalize::{Chunk, text_chunks};
use tokens::{Piece, Tokens, tokenize};

use crate::EngineError;

/// Text to model tokens. `None` when the text has nothing to pronounce.
pub fn phonemize(
    g2p: &mut G2p,
    symbol_ids: &HashMap<String, i64>,
    text: &str,
    austrian: bool,
) -> Result<Option<Tokens>, EngineError> {
    if text.trim().is_empty() {
        return Ok(None);
    }
    let mut pieces = Vec::new();
    for chunk in text_chunks(text) {
        pieces.push(match chunk {
            Chunk::Punctuation(p) => Piece::Punctuation(p),
            Chunk::Words(w) => Piece::Words(g2p.words(&w, austrian)?),
        });
    }
    Ok(tokenize(&pieces, symbol_ids))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde::Deserialize;

    use super::normalize::{normalize, normalize_text, prepare};
    use super::*;

    /// Reference outputs of the Python front end (`testdata/golden-de.json`).
    #[derive(Deserialize)]
    struct Case {
        text: String,
        normalized: String,
        de: String,
        at: String,
    }

    fn cases() -> Vec<Case> {
        serde_json::from_str(include_str!("../../testdata/golden-de.json")).unwrap()
    }

    #[test]
    fn normalizes_like_the_reference() {
        for case in cases() {
            assert_eq!(
                normalize_text(&normalize(&normalize_text(&prepare(&case.text)))),
                case.normalized,
                "{}",
                case.text
            );
        }
    }

    /// Needs the model files (`ENIF_ONNX_TEST_MODELS=<folder with apptor-g2p-de.onnx and .json>`)
    /// and ONNX Runtime dylib (`ENIF_ORT_LIB`).
    #[test]
    fn tokens_match_the_reference() {
        let Ok(dir) = std::env::var("ENIF_ONNX_TEST_MODELS") else {
            eprintln!("ENIF_ONNX_TEST_MODELS not set; skipped");
            return;
        };
        let Ok(ort_lib) = std::env::var("ENIF_ORT_LIB") else {
            eprintln!("ENIF_ORT_LIB not set; skipped");
            return;
        };
        let g2p_path = PathBuf::from(dir).join("apptor-g2p-de.onnx");
        let shared = g2p::G2pShared::load(&g2p_path).unwrap();
        let env = crate::init_ort(std::path::Path::new(&ort_lib)).unwrap();
        let sessions = crate::SessionFactory::new(env, 1, crate::OnnxDevice::Cpu);
        let mut reader = G2p::new(shared, sessions.open_single_thread(&g2p_path).unwrap());
        // ids are not compared (they come from the model's own symbol list); symbols and stress are
        let ids = HashMap::new();
        let mut mismatches = Vec::new();
        for case in cases() {
            for (austrian, expected) in [(false, &case.de), (true, &case.at)] {
                let tokens = phonemize(&mut reader, &ids, &case.text, austrian)
                    .unwrap()
                    .unwrap();
                let got: Vec<String> = tokens
                    .symbols
                    .iter()
                    .zip(&tokens.stress)
                    .map(|(s, t)| format!("{s}/{t}"))
                    .collect();
                if got.join(" ") != *expected {
                    mismatches.push(format!(
                        "{} (austrian={austrian})\n  got:  {}\n  want: {expected}",
                        case.text,
                        got.join(" ")
                    ));
                }
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }
}
