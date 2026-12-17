//! ONNX speech models for Enif's built-in ONNX Runtime engine.
//!
//! An ONNX file holds only the network; how text becomes its inputs depends on the model family. A family is
//! recognised from the JSON file next to the model (same name, `.json`), and its companion models are paired
//! from the same folder. Detection reads JSON only, so the scanner stays fast and needs no ONNX Runtime.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Inputs of a tiny-voca speech model (phoneme tokens with stress, a voice index and prosody controls).
const TINY_VOCA_INPUTS: [&str; 4] = ["tokens", "stress", "voice", "speed"];
/// Keys of the letter-to-sound model description (`apptor-g2p-de.json`).
const G2P_KEYS: [&str; 3] = ["chars", "units", "max_len"];
/// Voice entries that are speaking styles, not speakers (the Austrian accent of `apptor-tiny-tts-at`).
const STYLE_VOICES: [&str; 1] = ["AT"];
/// Front ends whose phoneme inventory the German letter-to-sound model reproduces.
const GERMAN_FRONTENDS: [&str; 2] = ["espeak", "own"];
/// Phone of the German inventory that the English tiny-voca inventory lacks.
const GERMAN_MARKER_PHONE: &str = "ç";
/// Name fragment of the optional Vocos vocoder that cleans up the generator's output.
const VOCODER_MARKER: &str = "vocos";
const ONNX_EXTENSION: &str = "onnx";
const JSON_EXTENSION: &str = "json";

/// How the engine turns text into model inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnnxFamily {
    /// tiny-voca architecture with a German front end (`apptor-tiny-tts`, `apptor-tiny-tts-at`): German number
    /// reading, a letter-to-sound model and the eSpeak-style German phoneme inventory.
    TinyVocaGerman,
}

impl OnnxFamily {
    pub fn label(self) -> &'static str {
        match self {
            Self::TinyVocaGerman => "tiny-voca (German)",
        }
    }

    /// Languages (primary subtags) the family's front end reads.
    pub fn languages(self) -> &'static [&'static str] {
        match self {
            Self::TinyVocaGerman => &["de"],
        }
    }
}

/// A text-to-speech model the ONNX engine can serve, with the companion files it needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxSpeechModel {
    pub family: OnnxFamily,
    /// Speaker voices in model order (speaking styles such as the Austrian accent are not listed).
    pub voices: Vec<String>,
    pub sample_rate: u32,
    /// The model has an `accent` input (0 = standard German, 1 = Austrian).
    #[serde(default)]
    pub accent: bool,
    /// Letter-to-sound model (`*.onnx` with its `.json`), required.
    pub g2p_path: PathBuf,
    /// Vocos vocoder, optional (without it the voice sounds buzzy).
    #[serde(default)]
    pub vocoder_path: Option<PathBuf>,
    /// Combined size of the companion files.
    #[serde(default)]
    pub companion_bytes: u64,
}

impl OnnxSpeechModel {
    pub fn languages(&self) -> &'static [&'static str] {
        self.family.languages()
    }
}

/// Hidden first argument that turns an Enif executable into an ONNX model server (`<enif> onnx-serve ...`).
pub const CHILD_COMMAND: &str = "onnx-serve";
/// Path a running ONNX model server answers health probes on.
pub const HEALTH_PATH: &str = "/health";
/// Version of the ONNX Runtime linked into Enif (the built-in engine's runtime version).
pub const ONNX_RUNTIME_VERSION: &str = "1.31";
const DEFAULT_HOST: &str = "127.0.0.1";

/// Command line of the ONNX model server child (after [`CHILD_COMMAND`]).
#[derive(Debug, Clone, PartialEq)]
pub struct OnnxServeArgs {
    pub model: PathBuf,
    /// Model id reported by the server.
    pub id: String,
    pub host: String,
    pub port: u16,
    /// CPU threads per request.
    pub threads: usize,
    /// Requests served at once.
    pub parallel: usize,
    /// Run the optional vocoder (on by default; off is faster and buzzier).
    pub vocoder: bool,
}

impl OnnxServeArgs {
    pub fn new(model: PathBuf, id: String, port: u16, threads: usize, parallel: usize) -> Self {
        Self {
            model,
            id,
            host: DEFAULT_HOST.into(),
            port,
            threads: threads.max(1),
            parallel: parallel.max(1),
            vocoder: true,
        }
    }

    /// Parses the arguments `to_args` writes.
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut model = None;
        let mut id = None;
        let mut host = DEFAULT_HOST.to_string();
        let mut port = None;
        let mut threads = 1;
        let mut parallel = 1;
        let mut vocoder = true;
        let mut it = args.iter();
        while let Some(flag) = it.next() {
            let mut value = || {
                it.next()
                    .cloned()
                    .ok_or_else(|| format!("{flag} needs a value"))
            };
            match flag.as_str() {
                "--model" => model = Some(PathBuf::from(value()?)),
                "--id" => id = Some(value()?),
                "--host" => host = value()?,
                "--port" => port = Some(value()?.parse().map_err(|e| format!("--port: {e}"))?),
                "--threads" => {
                    threads = value()?.parse().map_err(|e| format!("--threads: {e}"))?;
                }
                "--parallel" => {
                    parallel = value()?.parse().map_err(|e| format!("--parallel: {e}"))?;
                }
                "--no-vocoder" => vocoder = false,
                other => return Err(format!("unknown argument {other}")),
            }
        }
        let model: PathBuf = model.ok_or("--model is required")?;
        let id = id.unwrap_or_else(|| {
            model
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("onnx")
                .to_string()
        });
        Ok(Self {
            model,
            id,
            host,
            port: port.ok_or("--port is required")?,
            threads: threads.max(1),
            parallel: parallel.max(1),
            vocoder,
        })
    }

    /// The arguments after [`CHILD_COMMAND`].
    pub fn to_args(&self) -> Vec<String> {
        let mut args = vec![
            "--model".into(),
            self.model.display().to_string(),
            "--id".into(),
            self.id.clone(),
            "--host".into(),
            self.host.clone(),
            "--port".into(),
            self.port.to_string(),
            "--threads".into(),
            self.threads.to_string(),
            "--parallel".into(),
            self.parallel.to_string(),
        ];
        if !self.vocoder {
            args.push("--no-vocoder".into());
        }
        args
    }
}

/// The JSON description next to an ONNX file (`model.onnx` → `model.json`).
pub fn sidecar_path(onnx: &Path) -> PathBuf {
    onnx.with_extension(JSON_EXTENSION)
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn has_keys(v: &Value, keys: &[&str]) -> bool {
    keys.iter().all(|k| v.get(k).is_some())
}

/// What an `.onnx` file in a model folder is.
#[derive(Debug, Clone, PartialEq)]
pub enum OnnxFileKind {
    /// A speech model whose companions were all found.
    Speech(Box<OnnxSpeechModel>),
    /// A companion of a speech model (letter-to-sound model or vocoder), not a model on its own.
    Companion,
    /// A speech model of a known family that misses a required companion.
    Incomplete(&'static str),
    /// Not a model this engine knows.
    Unknown,
}

/// Classifies one `.onnx` file from its JSON description and its folder.
pub fn classify_onnx_file(path: &Path) -> OnnxFileKind {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if name.contains(VOCODER_MARKER) {
        return OnnxFileKind::Companion;
    }
    let Some(meta) = read_json(&sidecar_path(path)) else {
        return OnnxFileKind::Unknown;
    };
    if has_keys(&meta, &G2P_KEYS) {
        return OnnxFileKind::Companion;
    }
    let Some(family) = family_of(&meta) else {
        return OnnxFileKind::Unknown;
    };
    let dir = path.parent().unwrap_or(Path::new("."));
    let Some(g2p_path) = find_g2p(dir) else {
        return OnnxFileKind::Incomplete(
            "letter-to-sound model (apptor-g2p-de.onnx with its .json)",
        );
    };
    let vocoder_path = find_vocoder(dir);
    let voices = meta["voices"]
        .as_array()
        .map(|v| {
            v.iter()
                .filter_map(Value::as_str)
                .filter(|v| !STYLE_VOICES.contains(v))
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if voices.is_empty() {
        return OnnxFileKind::Unknown;
    }
    let file_len = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    let companion_bytes = file_len(&g2p_path)
        + file_len(&sidecar_path(&g2p_path))
        + vocoder_path.as_deref().map_or(0, file_len);
    OnnxFileKind::Speech(Box::new(OnnxSpeechModel {
        family,
        voices,
        sample_rate: meta["sample_rate"]
            .as_u64()
            .and_then(|r| u32::try_from(r).ok())
            .unwrap_or_default(),
        accent: inputs(&meta).any(|i| i == "accent"),
        g2p_path,
        vocoder_path,
        companion_bytes,
    }))
}

fn inputs(meta: &Value) -> impl Iterator<Item = &str> {
    meta["inputs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
}

fn family_of(meta: &Value) -> Option<OnnxFamily> {
    let tiny_voca = TINY_VOCA_INPUTS
        .iter()
        .all(|wanted| inputs(meta).any(|i| i == *wanted))
        && meta["sample_rate"].is_u64()
        && meta["symbols"].is_array();
    if !tiny_voca {
        return None;
    }
    let german_inventory = meta["symbols"]
        .as_array()
        .is_some_and(|s| s.iter().any(|x| x.as_str() == Some(GERMAN_MARKER_PHONE)));
    let frontend_ok = meta["frontend"]
        .as_str()
        .is_none_or(|f| GERMAN_FRONTENDS.contains(&f));
    (german_inventory && frontend_ok).then_some(OnnxFamily::TinyVocaGerman)
}

fn onnx_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case(ONNX_EXTENSION))
        })
        .collect();
    files.sort();
    files
}

fn find_g2p(dir: &Path) -> Option<PathBuf> {
    onnx_files(dir)
        .into_iter()
        .find(|p| read_json(&sidecar_path(p)).is_some_and(|m| has_keys(&m, &G2P_KEYS)))
}

fn find_vocoder(dir: &Path) -> Option<PathBuf> {
    onnx_files(dir).into_iter().find(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().contains(VOCODER_MARKER))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEECH_JSON: &str = r#"{"sample_rate":24000,"voices":["F2","M2","AT"],
        "symbols":["<pad>","p","ç"],"frontend":"espeak",
        "inputs":["tokens","stress","voice","speed","pitch_shift","pitch_range","accent"]}"#;
    const G2P_JSON: &str = r#"{"chars":["<pad>"],"units":["a"],"up":3,"max_len":40,"blank":1}"#;

    fn write(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn pairs_a_german_speech_model_with_its_companions() {
        let dir = tempfile::tempdir().unwrap();
        let model = write(dir.path(), "apptor-tiny-tts-at.onnx", "x");
        write(dir.path(), "apptor-tiny-tts-at.json", SPEECH_JSON);
        let g2p = write(dir.path(), "apptor-g2p-de.onnx", "xx");
        write(dir.path(), "apptor-g2p-de.json", G2P_JSON);
        let vocos = write(dir.path(), "apptor-vocos-de.int8.onnx", "xxx");

        let OnnxFileKind::Speech(m) = classify_onnx_file(&model) else {
            panic!("not recognised as a speech model");
        };
        assert_eq!(m.family, OnnxFamily::TinyVocaGerman);
        assert_eq!(m.voices, ["F2", "M2"], "the accent style is not a speaker");
        assert_eq!(m.sample_rate, 24_000);
        assert!(m.accent);
        assert_eq!(m.g2p_path, g2p);
        assert_eq!(m.vocoder_path.as_deref(), Some(vocos.as_path()));
        assert_eq!(classify_onnx_file(&g2p), OnnxFileKind::Companion);
        assert_eq!(classify_onnx_file(&vocos), OnnxFileKind::Companion);
    }

    #[test]
    fn server_arguments_round_trip() {
        let mut args = OnnxServeArgs::new(
            PathBuf::from("m/apptor-tiny-tts-de.onnx"),
            "apptor/apptor-tiny-tts/apptor-tiny-tts-de".into(),
            41_234,
            4,
            2,
        );
        assert_eq!(OnnxServeArgs::parse(&args.to_args()), Ok(args.clone()));
        args.vocoder = false;
        assert_eq!(OnnxServeArgs::parse(&args.to_args()), Ok(args));
        assert!(OnnxServeArgs::parse(&["--model".into()]).is_err());
        assert!(
            OnnxServeArgs::parse(&["--model".into(), "x.onnx".into()]).is_err(),
            "port required"
        );
    }

    #[test]
    fn missing_letter_to_sound_model_is_reported_and_unknown_files_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let model = write(dir.path(), "apptor-tiny-tts-de.onnx", "x");
        write(dir.path(), "apptor-tiny-tts-de.json", SPEECH_JSON);
        assert!(matches!(
            classify_onnx_file(&model),
            OnnxFileKind::Incomplete(_)
        ));
        let other = write(dir.path(), "classifier.onnx", "x");
        assert_eq!(classify_onnx_file(&other), OnnxFileKind::Unknown);
        write(dir.path(), "classifier.json", r#"{"labels":["a"]}"#);
        assert_eq!(classify_onnx_file(&other), OnnxFileKind::Unknown);
    }
}
