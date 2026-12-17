//! Mathematics read aloud in German: formulas, LaTeX and symbols to words, before the usual normalization
//! (port of apptor's `math_de.py`, Apache-2.0).
//!
//! `ζ(s) = 0 für Re(s) = 1/2` -> `Zeta von ess gleich 0 für Realteil von ess gleich ein halb`. Numbers stay
//! digits here; the normalizer spells them out afterwards. Plain prose is left alone.

use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};

use super::re::{group, is_match, opt, re, sub};

const GREEK: [(&str, &str); 27] = [
    ("alpha", "Alpha"),
    ("beta", "Beta"),
    ("gamma", "Gamma"),
    ("delta", "Delta"),
    ("epsilon", "Epsilon"),
    ("varepsilon", "Epsilon"),
    ("zeta", "Zeta"),
    ("eta", "Eta"),
    ("theta", "Theta"),
    ("vartheta", "Theta"),
    ("iota", "Iota"),
    ("kappa", "Kappa"),
    ("lambda", "Lambda"),
    ("mu", "Mü"),
    ("nu", "Nü"),
    ("xi", "Xi"),
    ("omicron", "Omikron"),
    ("pi", "Pi"),
    ("rho", "Rho"),
    ("sigma", "Sigma"),
    ("tau", "Tau"),
    ("upsilon", "Ypsilon"),
    ("phi", "Phi"),
    ("varphi", "Phi"),
    ("chi", "Chi"),
    ("psi", "Psi"),
    ("omega", "Omega"),
];
const GREEK_CHARS: &str = "αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΦΨΩϑϕϵ";
const GREEK_CHAR_NAMES: [&str; 38] = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "sigma", "tau", "upsilon", "phi",
    "chi", "psi", "omega", "gamma", "delta", "theta", "lambda", "xi", "pi", "sigma", "phi", "psi",
    "omega", "theta", "phi", "epsilon",
];
/// LaTeX commands and symbols to words (in the reference's order; longer keys are replaced first).
const WORDS: [(&str, &str); 82] = [
    (r"\infty", "unendlich"),
    ("∞", "unendlich"),
    (r"\to", "gegen"),
    (r"\rightarrow", "gegen"),
    ("→", "gegen"),
    (r"\Rightarrow", "daraus folgt"),
    ("⇒", "daraus folgt"),
    (r"\Leftrightarrow", "genau dann wenn"),
    ("⇔", "genau dann wenn"),
    (r"\cdot", "mal"),
    ("·", "mal"),
    ("⋅", "mal"),
    (r"\times", "mal"),
    ("×", "mal"),
    (r"\div", "durch"),
    ("÷", "durch"),
    (r"\leq", "kleiner gleich"),
    (r"\le", "kleiner gleich"),
    ("≤", "kleiner gleich"),
    (r"\geq", "größer gleich"),
    (r"\ge", "größer gleich"),
    ("≥", "größer gleich"),
    (r"\neq", "ungleich"),
    (r"\ne", "ungleich"),
    ("≠", "ungleich"),
    (r"\approx", "ungefähr"),
    ("≈", "ungefähr"),
    (r"\equiv", "identisch"),
    ("≡", "identisch"),
    (r"\sim", "ungefähr"),
    (r"\pm", "plus minus"),
    ("±", "plus minus"),
    (r"\in", "Element von"),
    ("∈", "Element von"),
    (r"\notin", "nicht Element von"),
    ("∉", "nicht Element von"),
    (r"\subset", "Teilmenge von"),
    ("⊂", "Teilmenge von"),
    (r"\cup", "vereinigt mit"),
    ("∪", "vereinigt mit"),
    (r"\cap", "geschnitten mit"),
    ("∩", "geschnitten mit"),
    (r"\forall", "für alle"),
    ("∀", "für alle"),
    (r"\exists", "es gibt"),
    ("∃", "es gibt"),
    (r"\partial", "d"),
    ("∂", "d"),
    (r"\nabla", "Nabla"),
    (r"\ldots", "und so weiter"),
    (r"\dots", "und so weiter"),
    (r"\cdots", "und so weiter"),
    ("…", "und so weiter"),
    (r"\mathbb{N}", "die natürlichen Zahlen"),
    ("ℕ", "die natürlichen Zahlen"),
    (r"\mathbb{Z}", "die ganzen Zahlen"),
    ("ℤ", "die ganzen Zahlen"),
    (r"\mathbb{Q}", "die rationalen Zahlen"),
    ("ℚ", "die rationalen Zahlen"),
    (r"\mathbb{R}", "die reellen Zahlen"),
    ("ℝ", "die reellen Zahlen"),
    (r"\mathbb{C}", "die komplexen Zahlen"),
    ("ℂ", "die komplexen Zahlen"),
    (r"\Re", "Realteil"),
    (r"\Im", "Imaginärteil"),
    (r"\ln", "Logarithmus naturalis"),
    (r"\log", "Logarithmus"),
    (r"\exp", "e hoch"),
    (r"\sin", "Sinus"),
    (r"\cos", "Kosinus"),
    (r"\tan", "Tangens"),
    (r"\lim", "Limes"),
    (r"\max", "Maximum"),
    (r"\min", "Minimum"),
    (r"\gcd", "größter gemeinsamer Teiler"),
    ("√", "Wurzel aus"),
    ("∑", "Summe"),
    ("∏", "Produkt"),
    ("∫", "Integral"),
    ("−", "-"),
    ("≪", "viel kleiner als"),
    ("≫", "viel größer als"),
];
const BIG: [(&str, &str); 4] = [
    ("sum", "Summe"),
    ("prod", "Produkt"),
    ("int", "Integral"),
    ("lim", "Limes"),
];
const FUNCS: [(&str, &str); 10] = [
    ("Re", "Realteil"),
    ("Im", "Imaginärteil"),
    ("ln", "Logarithmus naturalis"),
    ("log", "Logarithmus"),
    ("exp", "e hoch"),
    ("sin", "Sinus"),
    ("cos", "Kosinus"),
    ("tan", "Tangens"),
    ("li", "Integrallogarithmus"),
    ("Li", "Integrallogarithmus"),
];
const FRACTIONS: [((u32, u32), &str); 8] = [
    ((1, 2), "ein halb"),
    ((1, 3), "ein Drittel"),
    ((2, 3), "zwei Drittel"),
    ((1, 4), "ein Viertel"),
    ((3, 4), "drei Viertel"),
    ((1, 5), "ein Fünftel"),
    ((1, 8), "ein Achtel"),
    ((1, 10), "ein Zehntel"),
];
const LETTERS: [(char, &str); 26] = [
    ('a', "a"),
    ('b', "be"),
    ('c', "ze"),
    ('d', "de"),
    ('e', "e"),
    ('f', "eff"),
    ('g', "ge"),
    ('h', "ha"),
    ('i', "i"),
    ('j', "jott"),
    ('k', "ka"),
    ('l', "ell"),
    ('m', "emm"),
    ('n', "enn"),
    ('o', "o"),
    ('p', "pe"),
    ('q', "ku"),
    ('r', "err"),
    ('s', "ess"),
    ('t', "te"),
    ('u', "u"),
    ('v', "vau"),
    ('w', "we"),
    ('x', "iks"),
    ('y', "üpsilon"),
    ('z', "zett"),
];
const SUPER: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿⁱ";
const SUB: &str = "₀₁₂₃₄₅₆₇₈₉₊₋ₙᵢ";
const SCRIPT_PLAIN: &str = "0123456789+-ni";
/// One `{...}` argument (one level of nested braces).
const ARG: &str = r"\{((?:[^{}]|\{[^{}]*\})*)\}";
/// Left of an operator: a number, `)`, a single letter.
const OPERAND: &str = r"(?:(?<=\d)|(?<=\))|(?<=(?<![\w])[A-Za-z]))";
/// Exponents longer than this many words get an explicit end ("Ende Exponent").
const SHORT_EXPONENT_WORDS: usize = 2;

fn greek_name(key: &str) -> Option<&'static str> {
    GREEK.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

fn greek_char(c: char) -> Option<&'static str> {
    GREEK_CHARS
        .chars()
        .position(|g| g == c)
        .and_then(|i| greek_name(GREEK_CHAR_NAMES[i]))
}

fn func(name: &str) -> Option<&'static str> {
    FUNCS.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
}

fn fraction_word(a: &str, b: &str) -> Option<&'static str> {
    let (a, b): (u32, u32) = (a.parse().ok()?, b.parse().ok()?);
    FRACTIONS
        .iter()
        .find(|(k, _)| *k == (a, b))
        .map(|(_, v)| *v)
}

/// The words table sorted like the reference's `sorted(..., key=-len)` (stable, by length in characters).
fn words_by_length() -> &'static [(&'static str, &'static str)] {
    static SORTED: LazyLock<Vec<(&str, &str)>> = LazyLock::new(|| {
        let mut all: Vec<(&str, &str)> = WORDS.to_vec();
        all.sort_by_key(|(k, _)| std::cmp::Reverse(k.chars().count()));
        all
    });
    &SORTED
}

fn is_ascii_number(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn fraction(a: &str, b: &str) -> String {
    static SIMPLE: LazyLock<Regex> = LazyLock::new(|| re(r"^[^\s+\-]+$"));
    let (a, b) = (a.trim(), b.trim());
    if is_ascii_number(a)
        && is_ascii_number(b)
        && let Some(word) = fraction_word(a, b)
    {
        return format!(" {word} ");
    }
    let wrap = |x: &str| {
        if is_match(&SIMPLE, x) {
            x.to_string()
        } else {
            format!("( {x} )")
        }
    };
    format!(" {} durch {} ", wrap(a), wrap(b))
}

fn latex(t: &str) -> String {
    static TEXT: LazyLock<Regex> = LazyLock::new(|| {
        re(&format!(
            r"\\(?:text|mathrm|mathit|operatorname|mathbf|textbf)\s*{ARG}"
        ))
    });
    static SIZES: LazyLock<Regex> =
        LazyLock::new(|| re(r"\\(?:left|right|big|Big|bigg|Bigg)\b\s*"));
    static SPACES: LazyLock<Regex> = LazyLock::new(|| re(r"\\[,;:!]|\\quad|\\qquad|~"));
    static FRAC: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"\\[dt]?frac\s*{ARG}\s*{ARG}")));
    static ROOT_N: LazyLock<Regex> =
        LazyLock::new(|| re(&format!(r"\\sqrt\s*\[([^\]]+)\]\s*{ARG}")));
    static ROOT: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"\\sqrt\s*{ARG}")));
    static BIG_OP: LazyLock<Regex> = LazyLock::new(|| {
        re(
            r"\\(sum|prod|int|lim)(?![A-Za-z])\s*(?:_\s*(?:\{([^{}]*)\}|(\S))\s*)?(?:\^\s*(?:\{([^{}]*)\}|(\S))\s*)?",
        )
    });
    static COMMAND: LazyLock<Regex> = LazyLock::new(|| re(r"\\([A-Za-z]+)"));
    static COMMANDS: LazyLock<Vec<(Regex, String)>> = LazyLock::new(|| {
        words_by_length()
            .iter()
            .filter(|(k, _)| k.starts_with('\\'))
            .map(|(k, w)| {
                (
                    re(&format!("{}(?![A-Za-z])", fancy_regex::escape(k))),
                    format!(" {w} "),
                )
            })
            .collect()
    });

    let mut t = sub(&TEXT, t, |c: &Captures<str>| format!(" {} ", group(c, 1)));
    t = sub(&SIZES, &t, "");
    t = sub(&SPACES, &t, " ");
    for _ in 0..3 {
        // nested fractions and roots, innermost first
        t = sub(&FRAC, &t, |c: &Captures<str>| {
            fraction(group(c, 1), group(c, 2))
        });
        t = sub(&ROOT_N, &t, |c: &Captures<str>| {
            format!(" {}-te Wurzel aus ( {} ) ", group(c, 1), group(c, 2))
        });
        t = sub(&ROOT, &t, |c: &Captures<str>| {
            format!(" Wurzel aus ( {} ) ", group(c, 1))
        });
    }
    t = sub(&BIG_OP, &t, |c: &Captures<str>| {
        let op = group(c, 1);
        let name = BIG.iter().find(|(k, _)| *k == op).map_or(op, |(_, v)| *v);
        let low = opt(c, 2).or(opt(c, 3)).filter(|s| !s.is_empty());
        let high = opt(c, 4).or(opt(c, 5)).filter(|s| !s.is_empty());
        if op == "lim" {
            return match low {
                Some(low) => format!(" {name} für {low} "),
                None => format!(" {name} "),
            };
        }
        let mut out = format!(" {name}");
        if let Some(low) = low {
            out.push_str(&format!(" von {low}"));
        }
        if let Some(high) = high {
            out.push_str(&format!(" bis {high}"));
        }
        out + " über "
    });
    for (pattern, word) in COMMANDS.iter() {
        t = sub(pattern, &t, fancy_regex::NoExpand(word));
    }
    sub(&COMMAND, &t, |c: &Captures<str>| {
        let name = group(c, 1);
        format!(" {} ", greek_name(name).unwrap_or(name))
    })
}

fn power(c: &Captures<str>) -> String {
    let base = group(c, 1);
    let exp = opt(c, 2).or(opt(c, 3)).unwrap_or_default().trim();
    match exp {
        "2" => format!("{base} Quadrat"),
        "3" => format!("{base} hoch drei"),
        _ => {
            let end = if exp.split_whitespace().count() <= SHORT_EXPONENT_WORDS {
                " "
            } else {
                " Ende Exponent "
            };
            format!("{base} hoch {exp}{end}")
        }
    }
}

fn map_script(run: &str, from: &str) -> String {
    run.chars()
        .map(|c| {
            from.chars()
                .position(|f| f == c)
                .and_then(|i| SCRIPT_PLAIN.chars().nth(i))
                .unwrap_or(c)
        })
        .collect()
}

/// Formulas, LaTeX and mathematical symbols in `text` to German words; other text is returned unchanged.
pub fn speak_math(text: &str) -> String {
    static TRIGGER: LazyLock<Regex> = LazyLock::new(|| {
        re(&format!(
            r"[\\^_=+<>/$∑∏∫√∞≤≥≠≈±·×÷→⇒∈ℕℤℚℝℂ⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉{GREEK_CHARS}]"
        ))
    });
    static DISPLAY: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)\$\$(.+?)\$\$"));
    static INLINE: LazyLock<Regex> = LazyLock::new(|| re(r"(?<![\w$])\$([^$\n]{1,300}?)\$(?!\d)"));
    static PARENS: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)\\\((.+?)\\\)|\\\[(.+?)\\\]"));
    static SUPERS: LazyLock<Regex> = LazyLock::new(|| re(&format!("[{SUPER}]+")));
    static SUBS: LazyLock<Regex> = LazyLock::new(|| re(&format!("[{SUB}]+")));
    static POWER: LazyLock<Regex> =
        LazyLock::new(|| re(r"(\w|\))\s*\^\s*(?:\{([^{}]*)\}|(-?\w+))"));
    static INDEX: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=\w)_\s*(?:\{([^{}]*)\}|(\w))"));
    static CALL: LazyLock<Regex> = LazyLock::new(|| {
        let mut names: Vec<&str> = GREEK
            .iter()
            .map(|(_, v)| *v)
            .chain(FUNCS.iter().map(|(k, _)| *k))
            .collect();
        names.sort_by_key(|n| std::cmp::Reverse(n.chars().count()));
        re(&format!(
            r"(?<![\w])(?:({})\s*|([A-Za-z]))\(([^()]{{1,40}})\)",
            names.join("|")
        ))
    });
    static BARE_FUNC: LazyLock<Regex> =
        LazyLock::new(|| re(r"(?<![\w\\])(log|ln|sin|cos|tan|exp)(?!\w)"));
    static DIFFERENTIAL: LazyLock<Regex> = LazyLock::new(|| re(r"(?<![\w])d([a-z])(?![\w])"));
    static ROUND_THE_CLOCK: LazyLock<Regex> =
        LazyLock::new(|| re(r"(?<![\d/])24\s*/\s*7(?![\d/])"));
    static FACTORIAL: LazyLock<Regex> =
        LazyLock::new(|| re(r"(?:(?<=\d)|(?<=(?<![\w])[A-Za-z]))!(?=\s|$|[.,;:)])"));
    static IMAGINARY: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[\d\s])([+-])\s*i([a-z])\b"));
    static NUM_FRACTION: LazyLock<Regex> =
        LazyLock::new(|| re(r"(?<![\d/])(\d+)\s*/\s*(\d+)(?![\d/])"));
    static DIVIDE: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"{OPERAND}\s*/\s*(?=[\w(])")));
    static EQUALS: LazyLock<Regex> = LazyLock::new(|| re(r"\s*=\s*"));
    static PLUS: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[\w)])\s*\+\s*(?=[\w(])"));
    static SIGN_PLUS: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[\s(])\+(?=\w)"));
    static MINUS: LazyLock<Regex> = LazyLock::new(|| {
        re(&format!(
            r"{OPERAND}\s*-\s*(?=[\w(])(?![A-Za-zÄÖÜäöüß]{{2}})"
        ))
    });
    static TIMES: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"{OPERAND}\s*\*\s*(?=[\w(])")));
    static LESS: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[\w)])\s*<\s*(?=[\w(-])"));
    static GREATER: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[\w)])\s*>\s*(?=[\w(-])"));
    static SIGN_MINUS: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[\s(])-(?=[A-Za-z]\b)"));
    static GROUPING: LazyLock<Regex> =
        LazyLock::new(|| re(r"\(\s*([^()]*?\b(?:plus|minus|mal|durch|hoch)\b[^()]*?)\s*\)"));
    static LETTER: LazyLock<Regex> =
        LazyLock::new(|| re(r"(?<![\w.\-'])([A-Za-z])(?![\w\-']|\.\w)"));
    static BLANKS: LazyLock<Regex> = LazyLock::new(|| re(r"[ \t]+"));
    static SPACE_BEFORE_PUNCT: LazyLock<Regex> = LazyLock::new(|| re(r" ([.,;:!?])"));

    if !is_match(&TRIGGER, text) {
        return text.to_string();
    }
    let around = |c: &Captures<str>| format!(" {} ", latex(group(c, 1)));
    let mut t = sub(&DISPLAY, text, around);
    t = sub(&INLINE, &t, around);
    t = sub(&PARENS, &t, |c: &Captures<str>| {
        format!(" {} ", latex(opt(c, 1).or(opt(c, 2)).unwrap_or_default()))
    });
    if t.contains('\\') {
        t = latex(&t);
    }
    t = t
        .chars()
        .map(|c| match greek_char(c) {
            Some(name) => format!(" {name} "),
            None => c.to_string(),
        })
        .collect();
    t = sub(&SUPERS, &t, |c: &Captures<str>| {
        format!("^{{{}}}", map_script(group(c, 0), SUPER))
    });
    t = sub(&SUBS, &t, |c: &Captures<str>| {
        format!("_{{{}}}", map_script(group(c, 0), SUB))
    });
    for (sym, word) in words_by_length() {
        if !sym.starts_with('\\') {
            t = t.replace(sym, &format!(" {word} "));
        }
    }
    t = sub(&POWER, &t, power);
    t = sub(&INDEX, &t, |c: &Captures<str>| {
        format!(" {} ", opt(c, 1).or(opt(c, 2)).unwrap_or_default())
    });
    t = sub(&CALL, &t, |c: &Captures<str>| {
        let name = opt(c, 1).or(opt(c, 2)).unwrap_or_default();
        format!("{} von {}", func(name).unwrap_or(name), group(c, 3))
    });
    t = sub(&BARE_FUNC, &t, |c: &Captures<str>| {
        func(group(c, 1)).unwrap_or_default().to_string()
    });
    if t.contains("Integral") {
        t = sub(&DIFFERENTIAL, &t, |c: &Captures<str>| {
            format!("de {}", group(c, 1))
        });
    }
    t = sub(&ROUND_THE_CLOCK, &t, "vierundzwanzig sieben");
    t = sub(&FACTORIAL, &t, " Fakultät");
    t = sub(&IMAGINARY, &t, |c: &Captures<str>| {
        format!(" {} i mal {}", group(c, 1), group(c, 2))
    });
    t = sub(&NUM_FRACTION, &t, |c: &Captures<str>| {
        let (a, b) = (group(c, 1), group(c, 2));
        match fraction_word(a, b) {
            Some(word) => format!(" {word} "),
            None => format!(" {a} durch {b} "),
        }
    });
    t = sub(&DIVIDE, &t, " durch ");
    t = sub(&EQUALS, &t, " gleich ");
    t = sub(&PLUS, &t, " plus ");
    t = sub(&SIGN_PLUS, &t, " plus ");
    t = sub(&MINUS, &t, " minus ");
    t = sub(&TIMES, &t, " mal ");
    t = sub(&LESS, &t, " kleiner als ");
    t = sub(&GREATER, &t, " größer als ");
    t = sub(&SIGN_MINUS, &t, "minus ");
    t = sub(&GROUPING, &t, |c: &Captures<str>| {
        format!(" Klammer auf {} Klammer zu ", group(c, 1))
    });
    t = t.replace(['{', '}'], " ");
    t = sub(&LETTER, &t, |c: &Captures<str>| {
        let letter = group(c, 1)
            .chars()
            .next()
            .unwrap_or('a')
            .to_ascii_lowercase();
        LETTERS
            .iter()
            .find(|(l, _)| *l == letter)
            .map_or("", |(_, w)| *w)
            .to_string()
    });
    t = sub(&BLANKS, &t, " ");
    sub(&SPACE_BEFORE_PUNCT, &t, "$1").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_formulas_like_the_reference() {
        assert_eq!(
            speak_math("Die Funktion ζ(s) = 0 für Re(s) = 1/2 und x^2 + y^2 = r^2."),
            "Die Funktion Zeta von ess gleich 0 für Realteil von ess gleich ein halb und iks Quadrat plus üpsilon Quadrat gleich err Quadrat."
        );
        assert_eq!(
            speak_math(r"$\sum_{n=1}^{\infty} n^{-s}$"),
            "Summe von enn gleich 1 bis unendlich über enn hoch minus ess"
        );
        assert_eq!(speak_math("Ganz normaler Text."), "Ganz normaler Text.");
    }
}
