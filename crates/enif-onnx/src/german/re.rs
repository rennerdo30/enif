//! Small helpers over `fancy_regex` for the ported Python front end (lookaround, Unicode `\w`).

use fancy_regex::{Captures, Regex, Replacer};

/// Compiles a pattern written in this crate. Every pattern is covered by tests, so a failure is a bug here.
pub fn re(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|e| panic!("invalid front-end pattern {pattern:?}: {e}"))
}

/// `re.sub`: replaces every match. A runtime failure (backtracking limit) leaves the text unchanged.
pub fn sub(re: &Regex, text: &str, rep: impl Replacer) -> String {
    match re.try_replacen(text, 0, rep) {
        Ok(s) => s.into_owned(),
        Err(e) => {
            tracing::debug!("front-end pattern {} skipped: {e}", re.as_str());
            text.to_string()
        }
    }
}

/// Capture group `i`, or `None` when it did not take part in the match.
pub fn opt<'t>(c: &Captures<'t, str>, i: usize) -> Option<&'t str> {
    c.get(i).map(|m| m.as_str())
}

/// Capture group `i`, empty when it did not take part in the match.
pub fn group<'t>(c: &Captures<'t, str>, i: usize) -> &'t str {
    opt(c, i).unwrap_or_default()
}

/// Whether the pattern matches anywhere (a runtime failure counts as no match).
pub fn is_match(re: &Regex, text: &str) -> bool {
    re.is_match(text).unwrap_or(false)
}
