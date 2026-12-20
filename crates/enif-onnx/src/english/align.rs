//! Grapheme-to-phoneme Viterbi aligner (port of `dizione/align.py`, Apache-2.0).

use std::collections::HashMap;
use std::path::Path;

use crate::EngineError;

const MAX_RUN: usize = 4;
const UNSEEN: f64 = -14.0;

/// ARPABET symbol without its stress digit (`"AH0"` -> `"AH"`).
pub fn base(symbol: &str) -> &str {
    symbol.trim_end_matches(['0', '1', '2'])
}

/// Aligns a word's spelling to an ARPABET pronunciation using `align.json`.
pub struct Aligner {
    table: HashMap<String, HashMap<String, f64>>,
}

impl Aligner {
    pub fn load(path: &Path) -> Result<Self, EngineError> {
        let bytes = std::fs::read(path)
            .map_err(|e| EngineError::Model(format!("reading {}: {e}", path.display())))?;
        let table = serde_json::from_slice(&bytes)
            .map_err(|e| EngineError::Model(format!("{}: {e}", path.display())))?;
        Ok(Self { table })
    }

    fn score(&self, phone: &str, run: &str) -> f64 {
        if let Some(value) = self.table.get(phone).and_then(|m| m.get(run)) {
            return *value;
        }
        let len = run.chars().count() as f64;
        UNSEEN - 2.0 * (len - 1.0).abs()
    }

    /// Splits `word` into one run of letters per phoneme. Returns `None` when the word is too long
    /// for the pronunciation (e.g. an abbreviation such as `"dept"`).
    pub fn align(&self, word: &str, phones: &[&str]) -> Option<Vec<String>> {
        let bases: Vec<&str> = phones.iter().map(|p| base(p)).collect();
        let chars: Vec<char> = word.chars().collect();
        let letters = chars.len();
        let count = bases.len();
        if count == 0 || letters > MAX_RUN * count {
            return None;
        }
        // Byte offsets for each character index (0..=letters) for O(1) slicing.
        let mut offsets = Vec::with_capacity(letters + 1);
        for (idx, _) in word.char_indices() {
            offsets.push(idx);
        }
        offsets.push(word.len());

        let low = -1e18_f64;
        let width = letters + 1;
        let mut best = vec![low; (count + 1) * width];
        let mut step = vec![0usize; (count + 1) * width];
        best[0] = 0.0;

        for j in 1..=count {
            let phone = bases[j - 1];
            let prev_row = (j - 1) * width;
            let cur_row = j * width;
            for i in 0..=letters {
                let max_k = MAX_RUN.min(i);
                for k in 0..=max_k {
                    let prev_val = best[prev_row + i - k];
                    if prev_val > low {
                        let run = &word[offsets[i - k]..offsets[i]];
                        let value = prev_val + self.score(phone, run);
                        if value > best[cur_row + i] {
                            best[cur_row + i] = value;
                            step[cur_row + i] = k;
                        }
                    }
                }
            }
        }
        if best[count * width + letters] <= low {
            return None;
        }
        let mut runs = Vec::with_capacity(count);
        let mut i = letters;
        for j in (1..=count).rev() {
            let k = step[j * width + i];
            runs.push(word[offsets[i - k]..offsets[i]].to_string());
            i -= k;
        }
        runs.reverse();
        Some(runs)
    }
}
