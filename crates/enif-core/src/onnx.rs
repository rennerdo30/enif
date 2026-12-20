//! ONNX speech and transcription models for Enif's managed ONNX Runtime engine.
//!
//! An ONNX file holds only the network; how text or audio becomes its inputs depends on the model family.
//! A family is recognised from the JSON files next to the model, and its companion models are paired from
//! the same folder. Detection reads JSON only, so the scanner stays fast and needs no ONNX Runtime.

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
/// Name of the model description file used by English tiny-voca (`n4ze3m/tiny-voca`) and Kokoro.
const CONFIG_JSON: &str = "config.json";
/// Tokenizer file used by Kokoro-82M (`onnx-community/Kokoro-82M-v1.0-ONNX`).
const TOKENIZER_JSON: &str = "tokenizer.json";
/// Subfolder containing Kokoro voice style embeddings (`voices/*.bin`).
const VOICES_DIR: &str = "voices";
/// Subfolder containing the `onnx/model*.onnx` weight files in the upstream HF layout.
const ONNX_SUBDIR: &str = "onnx";
/// Subfolder containing the `dizione` English phonemizer data files.
const PHONEMIZER_DIR: &str = "phonemizer";
/// Phonemizer name in `config.json` for English tiny-voca.
const DIZIONE_PHONEMIZER: &str = "dizione";
/// `config.json` `model_type` values recognized as Kokoro-82M.
const KOKORO_MODEL_TYPES: [&str; 2] = ["style_text_to_speech_2", "kokoro"];
/// Kokoro-82M output sample rate in Hz.
const KOKORO_SAMPLE_RATE: u32 = 24_000;
/// Required data files inside `phonemizer/` for English `dizione` phonemization.
const DIZIONE_REQUIRED_FILES: [&str; 5] = [
    "lexicon.tsv",
    "align.json",
    "g2p.json",
    "g2p.npz",
    "homographs.json",
];
const ONNX_EXTENSION: &str = "onnx";
const JSON_EXTENSION: &str = "json";
const BIN_EXTENSION: &str = "bin";
const PARAKEET_MODEL_TYPE: &str = "nemo-conformer-tdt";
const PARAKEET_ENCODER_PREFIX: &str = "encoder-model";
const PARAKEET_DECODER_PREFIX: &str = "decoder_joint-model";
const PARAKEET_VOCAB_FILE: &str = "vocab.txt";
const PARAKEET_SAMPLE_RATE: u32 = 16_000;
const PARAKEET_DEFAULT_FEATURES: u64 = 128;
/// Parakeet v2 (English-only) has 1,025 vocab entries; v3 (25 European languages) has 8,193.
const PARAKEET_MULTILINGUAL_VOCAB_THRESHOLD: usize = 2048;

/// Inference task served by an ONNX model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnnxTask {
    /// Text-to-speech (`/v1/audio/speech`).
    #[default]
    Speech,
    /// Speech-to-text (`/v1/audio/transcriptions`).
    Transcription,
}

/// How the engine turns inputs into model tensors and decodes outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnnxFamily {
    /// tiny-voca architecture with a German front end (`apptor-tiny-tts`, `apptor-tiny-tts-at`): German number
    /// reading, a letter-to-sound model and the eSpeak-style German phoneme inventory.
    TinyVocaGerman,
    /// tiny-voca architecture with an English `dizione` front end (`n4ze3m/tiny-voca`): English text
    /// normalization, CMUdict-derived lexicon, homograph classifier and neural G2P.
    TinyVocaEnglish,
    /// Kokoro-82M neural TTS (multi-voice, GPU-capable).
    Kokoro,
    /// NVIDIA Parakeet TDT speech-to-text transducer (GPU-capable).
    ParakeetTdt,
}

impl OnnxFamily {
    pub fn task(self) -> OnnxTask {
        match self {
            Self::TinyVocaGerman | Self::TinyVocaEnglish | Self::Kokoro => OnnxTask::Speech,
            Self::ParakeetTdt => OnnxTask::Transcription,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::TinyVocaGerman => "tiny-voca (German)",
            Self::TinyVocaEnglish => "tiny-voca (English)",
            Self::Kokoro => "Kokoro",
            Self::ParakeetTdt => "Parakeet TDT",
        }
    }

    /// Languages (primary subtags) the family's front end handles.
    pub fn languages(self) -> &'static [&'static str] {
        match self {
            Self::TinyVocaGerman => &["de"],
            Self::TinyVocaEnglish => &["en"],
            Self::Kokoro => &["en", "es", "fr", "hi", "it", "ja", "pt", "zh"],
            Self::ParakeetTdt => &[
                "en", "bg", "hr", "cs", "da", "nl", "et", "fi", "fr", "de", "el", "hu", "it", "lv",
                "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
            ],
        }
    }

    /// Whether this family benefits from GPU acceleration (CUDA / CoreML / DirectML).
    /// Tiny speech models stay on CPU so they never take a GPU slot or evict LLMs.
    pub fn prefers_gpu(self) -> bool {
        match self {
            Self::TinyVocaGerman | Self::TinyVocaEnglish => false,
            Self::Kokoro | Self::ParakeetTdt => true,
        }
    }
}

/// An ONNX speech or transcription model the ONNX engine can serve, with the companion files it needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxSpeechModel {
    pub family: OnnxFamily,
    /// Inference task served by this model (defaults to `Speech` for backwards compatibility).
    #[serde(default)]
    pub task: OnnxTask,
    /// Speaker voices in model order (speaking styles such as the Austrian accent are not listed).
    pub voices: Vec<String>,
    pub sample_rate: u32,
    /// The model has an `accent` input (0 = standard German, 1 = Austrian).
    #[serde(default)]
    pub accent: bool,
    /// Letter-to-sound model (`*.onnx` with its `.json`), required for German tiny-voca.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g2p_path: Option<PathBuf>,
    /// Vocos vocoder, optional (without it German voices sound buzzy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocoder_path: Option<PathBuf>,
    /// Phonemizer data directory (`phonemizer/` with `dizione` files), required for English tiny-voca.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phonemizer_dir: Option<PathBuf>,
    /// Model configuration JSON (`config.json` or `<model>.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_path: Option<PathBuf>,
    /// Decoder/joint ONNX model (`decoder_joint-model*.onnx`), required for Parakeet TDT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder_path: Option<PathBuf>,
    /// Audio feature preprocessor ONNX model (`nemo128.onnx`), required for Parakeet TDT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preprocessor_path: Option<PathBuf>,
    /// SentencePiece vocabulary file (`vocab.txt`), required for Parakeet TDT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_path: Option<PathBuf>,
    /// Whether a multi-variant family (such as Parakeet TDT v3 vs v2) is multilingual.
    /// `Some(false)` marks English-only v2; `None` or `Some(true)` uses the family's full list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multilingual: Option<bool>,
    /// Combined size of the companion files.
    #[serde(default)]
    pub companion_bytes: u64,
}

impl OnnxSpeechModel {
    pub fn languages(&self) -> &'static [&'static str] {
        if self.family == OnnxFamily::ParakeetTdt && self.multilingual == Some(false) {
            return &["en"];
        }
        self.family.languages()
    }

    pub fn prefers_gpu(&self) -> bool {
        self.family.prefers_gpu()
    }
}

/// Hidden first argument that turns an Enif executable into an ONNX model server (`<enif> onnx-serve ...`).
pub const CHILD_COMMAND: &str = "onnx-serve";
/// Path a running ONNX model server answers health probes on.
pub const HEALTH_PATH: &str = "/health";
/// Minimum ONNX Runtime API version supported by the dynamically loaded library.
pub const ONNX_RUNTIME_VERSION: &str = "1.31";
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_DEVICE: &str = "cpu";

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
    /// Path to the dynamically loaded ONNX Runtime shared library (`onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib`).
    pub ort_lib: PathBuf,
    /// Requested execution device (`cpu`, `cuda`, `cuda:<id>`, `coreml`, `directml`).
    pub device: String,
    /// Verify that `--ort-lib` loads cleanly and exit without starting an HTTP server.
    pub check: bool,
}

impl OnnxServeArgs {
    pub fn new(
        model: PathBuf,
        id: String,
        port: u16,
        threads: usize,
        parallel: usize,
        ort_lib: PathBuf,
        device: String,
    ) -> Self {
        Self {
            model,
            id,
            host: DEFAULT_HOST.into(),
            port,
            threads: threads.max(1),
            parallel: parallel.max(1),
            vocoder: true,
            ort_lib,
            device: if device.trim().is_empty() {
                DEFAULT_DEVICE.into()
            } else {
                device
            },
            check: false,
        }
    }

    /// Arguments for `--check` mode: verifies that `ort_lib` loads cleanly and exits.
    pub fn check(ort_lib: PathBuf) -> Self {
        Self {
            model: PathBuf::new(),
            id: String::new(),
            host: DEFAULT_HOST.into(),
            port: 0,
            threads: 1,
            parallel: 1,
            vocoder: true,
            ort_lib,
            device: DEFAULT_DEVICE.into(),
            check: true,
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
        let mut ort_lib = None;
        let mut device = DEFAULT_DEVICE.to_string();
        let mut check = false;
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
                "--ort-lib" => ort_lib = Some(PathBuf::from(value()?)),
                "--device" => device = value()?,
                "--check" => check = true,
                other => return Err(format!("unknown argument {other}")),
            }
        }
        let ort_lib = ort_lib.ok_or("--ort-lib is required")?;
        if check {
            return Ok(Self {
                model: model.unwrap_or_default(),
                id: id.unwrap_or_default(),
                host,
                port: port.unwrap_or(0),
                threads: threads.max(1),
                parallel: parallel.max(1),
                vocoder,
                ort_lib,
                device,
                check: true,
            });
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
            ort_lib,
            device,
            check: false,
        })
    }

    /// The arguments after [`CHILD_COMMAND`].
    pub fn to_args(&self) -> Vec<String> {
        if self.check {
            return vec![
                "--ort-lib".into(),
                self.ort_lib.display().to_string(),
                "--check".into(),
            ];
        }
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
            "--ort-lib".into(),
            self.ort_lib.display().to_string(),
            "--device".into(),
            self.device.clone(),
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
    if name.contains(VOCODER_MARKER)
        || name.starts_with(PARAKEET_DECODER_PREFIX)
        || is_parakeet_preprocessor_name(&name)
    {
        return OnnxFileKind::Companion;
    }
    let sidecar = sidecar_path(path);
    if let Some(meta) = read_json(&sidecar) {
        if has_keys(&meta, &G2P_KEYS) {
            return OnnxFileKind::Companion;
        }
        if let Some(family) = family_of(&meta) {
            return classify_german_tiny_voca(path, &sidecar, &meta, family);
        }
    }
    if let Some(kind) = classify_english_tiny_voca(path) {
        return kind;
    }
    if let Some(kind) = classify_kokoro(path) {
        return kind;
    }
    if let Some(kind) = classify_parakeet_tdt(path) {
        return kind;
    }
    OnnxFileKind::Unknown
}

fn is_parakeet_preprocessor_name(lower_name: &str) -> bool {
    matches!(lower_name, "nemo128.onnx" | "nemo80.onnx")
}

/// Extracts the precision suffix of a Parakeet-TDT encoder filename (e.g. `encoder-model.int8.onnx`
/// → `".int8"`, `encoder-model.onnx` → `""`).
pub fn parakeet_encoder_suffix(file_name: &str) -> Option<&str> {
    let lower = file_name.to_ascii_lowercase();
    if !lower.starts_with(PARAKEET_ENCODER_PREFIX) || !lower.ends_with(".onnx") {
        return None;
    }
    let suffix = &file_name[PARAKEET_ENCODER_PREFIX.len()..file_name.len() - ".onnx".len()];
    if suffix.is_empty() || suffix.starts_with('.') {
        Some(suffix)
    } else {
        None
    }
}

/// Quantization label for a Parakeet-TDT encoder path (`INT8`, `FP16`, `FP32`, ...).
pub fn parakeet_quant_label(path: &Path) -> Option<String> {
    let file_name = path.file_name()?.to_str()?;
    let suffix = parakeet_encoder_suffix(file_name)?;
    let tag = suffix.strip_prefix('.').unwrap_or(suffix);
    if tag.is_empty() {
        Some("FP32".to_string())
    } else {
        Some(tag.to_ascii_uppercase())
    }
}

fn external_data_path(onnx: &Path) -> PathBuf {
    let mut name = onnx.as_os_str().to_os_string();
    name.push(".data");
    PathBuf::from(name)
}

fn classify_parakeet_tdt(path: &Path) -> Option<OnnxFileKind> {
    let file_name = path.file_name()?.to_str()?;
    let suffix = parakeet_encoder_suffix(file_name)?;
    let dir = path.parent()?;
    let config_path = dir.join(CONFIG_JSON);
    let meta = read_json(&config_path)?;
    if meta["model_type"].as_str() != Some(PARAKEET_MODEL_TYPE) {
        return None;
    }
    let decoder_name = format!("{PARAKEET_DECODER_PREFIX}{suffix}.{ONNX_EXTENSION}");
    let decoder_path = find_file_case_insensitive(dir, &decoder_name);
    let Some(decoder_path) = decoder_path else {
        return Some(OnnxFileKind::Incomplete(
            "decoder/joint model (decoder_joint-model*.onnx)",
        ));
    };
    let features = meta["features_size"]
        .as_u64()
        .unwrap_or(PARAKEET_DEFAULT_FEATURES);
    let preproc_name = format!("nemo{features}.{ONNX_EXTENSION}");
    let Some(preprocessor_path) = find_file_case_insensitive(dir, &preproc_name) else {
        return Some(OnnxFileKind::Incomplete(
            "audio preprocessor (nemo128.onnx)",
        ));
    };
    let Some(vocab_path) = find_file_case_insensitive(dir, PARAKEET_VOCAB_FILE) else {
        return Some(OnnxFileKind::Incomplete("vocabulary (vocab.txt)"));
    };
    let vocab_entries = std::fs::read_to_string(&vocab_path)
        .map(|text| text.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0);
    let multilingual = Some(vocab_entries > PARAKEET_MULTILINGUAL_VOCAB_THRESHOLD);

    let file_len = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    let encoder_data = external_data_path(path);
    let decoder_data = external_data_path(&decoder_path);
    let companion_bytes = file_len(&decoder_path)
        + file_len(&decoder_data)
        + file_len(&encoder_data)
        + file_len(&preprocessor_path)
        + file_len(&vocab_path)
        + file_len(&config_path);

    Some(OnnxFileKind::Speech(Box::new(OnnxSpeechModel {
        family: OnnxFamily::ParakeetTdt,
        task: OnnxFamily::ParakeetTdt.task(),
        voices: Vec::new(),
        sample_rate: PARAKEET_SAMPLE_RATE,
        accent: false,
        g2p_path: None,
        vocoder_path: None,
        phonemizer_dir: None,
        config_path: Some(config_path),
        decoder_path: Some(decoder_path),
        preprocessor_path: Some(preprocessor_path),
        vocab_path: Some(vocab_path),
        multilingual,
        companion_bytes,
    })))
}

fn find_file_case_insensitive(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(name))
        })
}

fn classify_german_tiny_voca(
    path: &Path,
    sidecar: &Path,
    meta: &Value,
    family: OnnxFamily,
) -> OnnxFileKind {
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
        task: family.task(),
        voices,
        sample_rate: meta["sample_rate"]
            .as_u64()
            .and_then(|r| u32::try_from(r).ok())
            .unwrap_or_default(),
        accent: inputs(meta).any(|i| i == "accent"),
        g2p_path: Some(g2p_path),
        vocoder_path,
        phonemizer_dir: None,
        config_path: Some(sidecar.to_path_buf()),
        decoder_path: None,
        preprocessor_path: None,
        vocab_path: None,
        multilingual: None,
        companion_bytes,
    }))
}

fn classify_english_tiny_voca(path: &Path) -> Option<OnnxFileKind> {
    let dir = path.parent()?;
    // Support both flat layout (`<root>/model.onnx` + `<root>/config.json` + `<root>/phonemizer/`)
    // and upstream HF layout (`<root>/onnx/model.onnx` + `<root>/config.json` + `<root>/phonemizer/`).
    let mut candidate_roots = vec![dir];
    if dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case(ONNX_SUBDIR))
        && let Some(parent) = dir.parent()
    {
        candidate_roots.push(parent);
    }

    for root in candidate_roots {
        let config_path = root.join(CONFIG_JSON);
        let Some(meta) = read_json(&config_path) else {
            continue;
        };
        if !is_english_tiny_voca_config(&meta) {
            continue;
        }
        if let Some(configured_file) = meta["onnx"]["file"].as_str() {
            let expected_path = root.join(configured_file);
            let expected_name = Path::new(configured_file).file_name();
            let same_path = expected_path == path;
            let flat_same_name = root == dir && expected_name == path.file_name();
            if !same_path && !flat_same_name {
                continue;
            }
        }
        let voices: Vec<String> = meta["voices"]
            .as_array()
            .map(|v| {
                v.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        if voices.is_empty() {
            return Some(OnnxFileKind::Unknown);
        }
        let phonemizer_dir = root.join(PHONEMIZER_DIR);
        let has_phonemizer = DIZIONE_REQUIRED_FILES
            .iter()
            .all(|name| phonemizer_dir.join(name).is_file());
        if !has_phonemizer {
            return Some(OnnxFileKind::Incomplete(
                "dizione phonemizer files (phonemizer/lexicon.tsv, align.json, g2p.json, g2p.npz, homographs.json)",
            ));
        }
        let file_len = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
        let phonemizer_bytes: u64 = std::fs::read_dir(&phonemizer_dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.metadata().ok())
            .filter(|m| m.is_file())
            .map(|m| m.len())
            .sum();
        let companion_bytes = file_len(&config_path) + phonemizer_bytes;
        let sample_rate = meta["sample_rate"]
            .as_u64()
            .or_else(|| meta["model"]["sample_rate"].as_u64())
            .and_then(|r| u32::try_from(r).ok())
            .unwrap_or_default();
        return Some(OnnxFileKind::Speech(Box::new(OnnxSpeechModel {
            family: OnnxFamily::TinyVocaEnglish,
            task: OnnxFamily::TinyVocaEnglish.task(),
            voices,
            sample_rate,
            accent: false,
            g2p_path: None,
            vocoder_path: None,
            phonemizer_dir: Some(phonemizer_dir),
            config_path: Some(config_path),
            decoder_path: None,
            preprocessor_path: None,
            vocab_path: None,
            multilingual: None,
            companion_bytes,
        })));
    }
    None
}

fn is_english_tiny_voca_config(meta: &Value) -> bool {
    if meta["phonemizer"]["name"].as_str() != Some(DIZIONE_PHONEMIZER) {
        return false;
    }
    let Some(onnx_inputs) = meta["onnx"]["inputs"].as_array() else {
        return false;
    };
    let has_inputs = TINY_VOCA_INPUTS
        .iter()
        .all(|wanted| onnx_inputs.iter().any(|i| i.as_str() == Some(*wanted)));
    let has_rate = meta["sample_rate"].is_u64() || meta["model"]["sample_rate"].is_u64();
    has_inputs && has_rate && meta["vocab"].is_object()
}

fn classify_kokoro(path: &Path) -> Option<OnnxFileKind> {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !(stem == "model" || stem.starts_with("model_") || stem.contains("kokoro")) {
        return None;
    }
    let dir = path.parent()?;
    let mut candidate_roots = vec![dir];
    if dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case(ONNX_SUBDIR))
        && let Some(parent) = dir.parent()
    {
        candidate_roots.push(parent);
    }

    for root in candidate_roots {
        let config_path = root.join(CONFIG_JSON);
        let tokenizer_path = root.join(TOKENIZER_JSON);
        let config_is_kokoro = read_json(&config_path).is_some_and(|meta| is_kokoro_config(&meta));
        let tokenizer_is_kokoro =
            read_json(&tokenizer_path).is_some_and(|tok| is_kokoro_tokenizer(&tok));
        if !config_is_kokoro && !tokenizer_is_kokoro {
            continue;
        }
        if !tokenizer_path.is_file() {
            return Some(OnnxFileKind::Incomplete("Kokoro tokenizer.json"));
        }
        let voices_dir = root.join(VOICES_DIR);
        let mut voices = Vec::new();
        let mut voices_bytes = 0u64;
        for entry in std::fs::read_dir(&voices_dir)
            .into_iter()
            .flatten()
            .flatten()
        {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(BIN_EXTENSION))
                && let Some(v) = p.file_stem().and_then(|s| s.to_str())
            {
                voices.push(v.to_string());
                voices_bytes += entry.metadata().map_or(0, |m| m.len());
            }
        }
        voices.sort();
        if voices.is_empty() {
            return Some(OnnxFileKind::Incomplete(
                "Kokoro voice embeddings (voices/*.bin)",
            ));
        }
        let phonemizer_dir = root.join(PHONEMIZER_DIR);
        let has_phonemizer = DIZIONE_REQUIRED_FILES
            .iter()
            .all(|name| phonemizer_dir.join(name).is_file());
        if !has_phonemizer {
            return Some(OnnxFileKind::Incomplete(
                "dizione phonemizer files (phonemizer/lexicon.tsv, align.json, g2p.json, g2p.npz, homographs.json)",
            ));
        }
        let file_len = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
        let phonemizer_bytes: u64 = std::fs::read_dir(&phonemizer_dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.metadata().ok())
            .filter(|m| m.is_file())
            .map(|m| m.len())
            .sum();
        let companion_bytes =
            file_len(&config_path) + file_len(&tokenizer_path) + voices_bytes + phonemizer_bytes;
        let primary_config = if config_path.is_file() {
            config_path
        } else {
            tokenizer_path
        };
        return Some(OnnxFileKind::Speech(Box::new(OnnxSpeechModel {
            family: OnnxFamily::Kokoro,
            task: OnnxFamily::Kokoro.task(),
            voices,
            sample_rate: KOKORO_SAMPLE_RATE,
            accent: false,
            g2p_path: None,
            vocoder_path: None,
            phonemizer_dir: Some(phonemizer_dir),
            config_path: Some(primary_config),
            decoder_path: None,
            preprocessor_path: None,
            vocab_path: None,
            multilingual: None,
            companion_bytes,
        })));
    }
    None
}

fn is_kokoro_config(meta: &Value) -> bool {
    meta["model_type"].as_str().is_some_and(|t| {
        KOKORO_MODEL_TYPES
            .iter()
            .any(|expected| t.eq_ignore_ascii_case(expected))
    })
}

fn is_kokoro_tokenizer(tok: &Value) -> bool {
    let Some(vocab) = tok["model"]["vocab"].as_object() else {
        return false;
    };
    ["$", "A", "I", "O", "ˈ", "ˌ"]
        .iter()
        .all(|sym| vocab.contains_key(*sym))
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

    const ENGLISH_CONFIG_JSON: &str = r#"{
        "sample_rate": 24000,
        "voices": ["F2", "M2"],
        "phonemizer": {"name": "dizione", "version": 4},
        "onnx": {
            "file": "onnx/model.onnx",
            "inputs": ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range"],
            "outputs": ["audio", "durations"]
        },
        "vocab": {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    }"#;

    fn write(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, body).unwrap();
        p
    }

    fn write_dizione_phonemizer(root: &Path) -> PathBuf {
        let dir = root.join("phonemizer");
        for name in DIZIONE_REQUIRED_FILES {
            write(&dir, name, "data");
        }
        dir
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
        assert_eq!(m.family.label(), "tiny-voca (German)");
        assert_eq!(m.languages(), ["de"]);
        assert_eq!(m.voices, ["F2", "M2"], "the accent style is not a speaker");
        assert_eq!(m.sample_rate, 24_000);
        assert!(m.accent);
        assert_eq!(m.g2p_path.as_deref(), Some(g2p.as_path()));
        assert_eq!(m.vocoder_path.as_deref(), Some(vocos.as_path()));
        assert!(m.phonemizer_dir.is_none());
        assert_eq!(classify_onnx_file(&g2p), OnnxFileKind::Companion);
        assert_eq!(classify_onnx_file(&vocos), OnnxFileKind::Companion);
    }

    #[test]
    fn detects_english_tiny_voca_in_hf_and_flat_layouts() {
        // Upstream HF layout: <root>/onnx/model.onnx + <root>/config.json + <root>/phonemizer/*
        let hf = tempfile::tempdir().unwrap();
        let model = write(hf.path(), "onnx/model.onnx", "weights");
        let cfg = write(hf.path(), "config.json", ENGLISH_CONFIG_JSON);
        let phon = write_dizione_phonemizer(hf.path());

        let OnnxFileKind::Speech(m) = classify_onnx_file(&model) else {
            panic!("HF layout not recognised as English tiny-voca");
        };
        assert_eq!(m.family, OnnxFamily::TinyVocaEnglish);
        assert_eq!(m.family.label(), "tiny-voca (English)");
        assert_eq!(m.languages(), ["en"]);
        assert_eq!(m.voices, ["F2", "M2"]);
        assert_eq!(m.sample_rate, 24_000);
        assert!(!m.accent);
        assert!(m.g2p_path.is_none());
        assert!(m.vocoder_path.is_none());
        assert_eq!(m.phonemizer_dir.as_deref(), Some(phon.as_path()));
        assert_eq!(m.config_path.as_deref(), Some(cfg.as_path()));
        assert_eq!(
            m.companion_bytes,
            ENGLISH_CONFIG_JSON.len() as u64 + 4 * DIZIONE_REQUIRED_FILES.len() as u64
        );

        // Unrelated .onnx inside onnx/ should not be misclassified.
        let other = write(hf.path(), "onnx/unrelated.onnx", "other");
        assert_eq!(classify_onnx_file(&other), OnnxFileKind::Unknown);

        // Flat layout: <root>/model.onnx + <root>/config.json + <root>/phonemizer/*
        let flat = tempfile::tempdir().unwrap();
        let flat_model = write(flat.path(), "model.onnx", "weights");
        write(flat.path(), "config.json", ENGLISH_CONFIG_JSON);
        write_dizione_phonemizer(flat.path());
        let OnnxFileKind::Speech(fm) = classify_onnx_file(&flat_model) else {
            panic!("flat layout not recognised as English tiny-voca");
        };
        assert_eq!(fm.family, OnnxFamily::TinyVocaEnglish);
        assert_eq!(fm.voices, ["F2", "M2"]);

        // Missing phonemizer files -> Incomplete
        let incomplete = tempfile::tempdir().unwrap();
        let inc_model = write(incomplete.path(), "onnx/model.onnx", "weights");
        write(incomplete.path(), "config.json", ENGLISH_CONFIG_JSON);
        write(incomplete.path(), "phonemizer/lexicon.tsv", "data");
        assert!(matches!(
            classify_onnx_file(&inc_model),
            OnnxFileKind::Incomplete(_)
        ));
    }

    #[test]
    fn deserializes_legacy_german_onnx_speech_model_json() {
        let legacy = r#"{
            "family": "tiny_voca_german",
            "voices": ["F2", "M2"],
            "sample_rate": 24000,
            "accent": true,
            "g2p_path": "/tmp/apptor-g2p-de.onnx",
            "vocoder_path": "/tmp/apptor-vocos-de.int8.onnx",
            "companion_bytes": 1234
        }"#;
        let parsed: OnnxSpeechModel = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.family, OnnxFamily::TinyVocaGerman);
        assert_eq!(parsed.task, OnnxTask::Speech);
        assert!(!parsed.prefers_gpu());
        assert_eq!(
            parsed.g2p_path.as_deref(),
            Some(Path::new("/tmp/apptor-g2p-de.onnx"))
        );
        assert!(parsed.phonemizer_dir.is_none());
        assert!(parsed.config_path.is_none());
    }

    #[test]
    fn onnx_family_metadata_matches_task_and_gpu_preference() {
        assert_eq!(OnnxFamily::TinyVocaGerman.task(), OnnxTask::Speech);
        assert!(!OnnxFamily::TinyVocaGerman.prefers_gpu());
        assert_eq!(OnnxFamily::TinyVocaEnglish.task(), OnnxTask::Speech);
        assert!(!OnnxFamily::TinyVocaEnglish.prefers_gpu());
        assert_eq!(OnnxFamily::Kokoro.task(), OnnxTask::Speech);
        assert!(OnnxFamily::Kokoro.prefers_gpu());
        assert_eq!(OnnxFamily::ParakeetTdt.task(), OnnxTask::Transcription);
        assert!(OnnxFamily::ParakeetTdt.prefers_gpu());
    }

    #[test]
    fn server_arguments_round_trip() {
        let mut args = OnnxServeArgs::new(
            PathBuf::from("m/apptor-tiny-tts-de.onnx"),
            "apptor/apptor-tiny-tts/apptor-tiny-tts-de".into(),
            41_234,
            4,
            2,
            PathBuf::from("runtime/onnx/cpu/v1.32.0/lib/onnxruntime.dll"),
            "cpu".into(),
        );
        assert_eq!(OnnxServeArgs::parse(&args.to_args()), Ok(args.clone()));
        args.vocoder = false;
        args.device = "cuda:1".into();
        assert_eq!(OnnxServeArgs::parse(&args.to_args()), Ok(args));

        let check = OnnxServeArgs::check(PathBuf::from("/opt/ort/libonnxruntime.so"));
        assert_eq!(OnnxServeArgs::parse(&check.to_args()), Ok(check));

        assert!(OnnxServeArgs::parse(&["--model".into()]).is_err());
        assert!(
            OnnxServeArgs::parse(&[
                "--model".into(),
                "x.onnx".into(),
                "--port".into(),
                "8080".into()
            ])
            .is_err(),
            "ort-lib required"
        );
        assert!(
            OnnxServeArgs::parse(&[
                "--model".into(),
                "x.onnx".into(),
                "--ort-lib".into(),
                "ort.dll".into()
            ])
            .is_err(),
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

    const KOKORO_CONFIG_JSON: &str = r#"{"model_type":"style_text_to_speech_2"}"#;
    const KOKORO_TOKENIZER_JSON: &str =
        r#"{"model":{"vocab":{"$":0," ":16,"A":24,"I":25,"O":31,"ˈ":156,"ˌ":157}}}"#;

    #[test]
    fn detects_kokoro_in_hf_and_flat_layouts_and_reports_missing_companions() {
        let hf = tempfile::tempdir().unwrap();
        let q8 = write(hf.path(), "onnx/model_quantized.onnx", "weights-q8");
        let fp32 = write(hf.path(), "onnx/model.onnx", "weights-fp32");
        let cfg = write(hf.path(), "config.json", KOKORO_CONFIG_JSON);
        write(hf.path(), "tokenizer.json", KOKORO_TOKENIZER_JSON);
        write(hf.path(), "voices/am_michael.bin", "v1");
        write(hf.path(), "voices/af_heart.bin", "v22");
        let phon = write_dizione_phonemizer(hf.path());

        for model in [&q8, &fp32] {
            let OnnxFileKind::Speech(m) = classify_onnx_file(model) else {
                panic!("Kokoro model {} not recognised", model.display());
            };
            assert_eq!(m.family, OnnxFamily::Kokoro);
            assert_eq!(m.task, OnnxTask::Speech);
            assert_eq!(m.sample_rate, 24_000);
            assert_eq!(m.voices, ["af_heart", "am_michael"]);
            assert!(m.prefers_gpu());
            assert_eq!(m.config_path.as_deref(), Some(cfg.as_path()));
            assert_eq!(m.phonemizer_dir.as_deref(), Some(phon.as_path()));
            assert_eq!(
                m.companion_bytes,
                KOKORO_CONFIG_JSON.len() as u64
                    + KOKORO_TOKENIZER_JSON.len() as u64
                    + 2
                    + 3
                    + 4 * DIZIONE_REQUIRED_FILES.len() as u64
            );
        }

        // Unrelated .onnx inside onnx/ should not be misclassified as Kokoro.
        let unrelated = write(hf.path(), "onnx/helper.onnx", "other");
        assert_eq!(classify_onnx_file(&unrelated), OnnxFileKind::Unknown);

        // Flat kokoro*.onnx detected via tokenizer.json even without config.json.
        let flat = tempfile::tempdir().unwrap();
        let flat_model = write(flat.path(), "kokoro-v1.0.onnx", "weights");
        write(flat.path(), "tokenizer.json", KOKORO_TOKENIZER_JSON);
        write(flat.path(), "voices/af_heart.bin", "voice");
        write_dizione_phonemizer(flat.path());
        let OnnxFileKind::Speech(fm) = classify_onnx_file(&flat_model) else {
            panic!("flat kokoro not recognised");
        };
        assert_eq!(fm.family, OnnxFamily::Kokoro);
        assert_eq!(fm.voices, ["af_heart"]);

        // Missing voices or phonemizer -> Incomplete.
        let no_voices = tempfile::tempdir().unwrap();
        let nv_model = write(no_voices.path(), "onnx/model.onnx", "w");
        write(no_voices.path(), "config.json", KOKORO_CONFIG_JSON);
        write(no_voices.path(), "tokenizer.json", KOKORO_TOKENIZER_JSON);
        write_dizione_phonemizer(no_voices.path());
        assert!(matches!(
            classify_onnx_file(&nv_model),
            OnnxFileKind::Incomplete(_)
        ));

        let no_phon = tempfile::tempdir().unwrap();
        let np_model = write(no_phon.path(), "onnx/model.onnx", "w");
        write(no_phon.path(), "config.json", KOKORO_CONFIG_JSON);
        write(no_phon.path(), "tokenizer.json", KOKORO_TOKENIZER_JSON);
        write(no_phon.path(), "voices/af_heart.bin", "v");
        assert!(matches!(
            classify_onnx_file(&np_model),
            OnnxFileKind::Incomplete(_)
        ));
    }

    const PARAKEET_CONFIG_JSON: &str = r#"{
        "model_type": "nemo-conformer-tdt",
        "max_audio_samples": 6399999,
        "features_size": 128,
        "subsampling_factor": 8,
        "encoder_hidden_size": 1024,
        "decoder_layers": 2,
        "decoder_hidden_size": 640
    }"#;

    #[test]
    fn detects_parakeet_tdt_v2_and_v3_variants_and_hides_companions() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "config.json", PARAKEET_CONFIG_JSON);
        let preproc = write(dir.path(), "nemo128.onnx", "preproc");

        // v3 multilingual vocab (> 2048 tokens)
        let v3_vocab: String = (0..2100).map(|i| format!("tok{i} {i}\n")).collect();
        let vocab = write(dir.path(), "vocab.txt", &v3_vocab);

        let enc_int8 = write(dir.path(), "encoder-model.int8.onnx", "enc8");
        let dec_int8 = write(dir.path(), "decoder_joint-model.int8.onnx", "dec8");
        let enc_fp16 = write(dir.path(), "encoder-model.fp16.onnx", "enc16");
        let dec_fp16 = write(dir.path(), "decoder_joint-model.fp16.onnx", "dec16");
        let enc_fp32 = write(dir.path(), "encoder-model.onnx", "enc32");
        write(dir.path(), "encoder-model.onnx.data", "extweights");
        let dec_fp32 = write(dir.path(), "decoder_joint-model.onnx", "dec32");

        // Companions are never listed as standalone models.
        assert_eq!(classify_onnx_file(&preproc), OnnxFileKind::Companion);
        assert_eq!(classify_onnx_file(&dec_int8), OnnxFileKind::Companion);
        assert_eq!(classify_onnx_file(&dec_fp16), OnnxFileKind::Companion);
        assert_eq!(classify_onnx_file(&dec_fp32), OnnxFileKind::Companion);

        let OnnxFileKind::Speech(m8) = classify_onnx_file(&enc_int8) else {
            panic!("INT8 Parakeet encoder not detected");
        };
        assert_eq!(m8.family, OnnxFamily::ParakeetTdt);
        assert_eq!(m8.task, OnnxTask::Transcription);
        assert_eq!(m8.sample_rate, 16_000);
        assert_eq!(m8.decoder_path.as_deref(), Some(dec_int8.as_path()));
        assert_eq!(m8.preprocessor_path.as_deref(), Some(preproc.as_path()));
        assert_eq!(m8.vocab_path.as_deref(), Some(vocab.as_path()));
        assert_eq!(m8.multilingual, Some(true));
        assert!(m8.languages().contains(&"de"));
        assert!(m8.languages().contains(&"en"));
        assert_eq!(parakeet_quant_label(&enc_int8).as_deref(), Some("INT8"));

        let OnnxFileKind::Speech(m16) = classify_onnx_file(&enc_fp16) else {
            panic!("FP16 Parakeet encoder not detected");
        };
        assert_eq!(m16.decoder_path.as_deref(), Some(dec_fp16.as_path()));
        assert_eq!(parakeet_quant_label(&enc_fp16).as_deref(), Some("FP16"));

        let OnnxFileKind::Speech(m32) = classify_onnx_file(&enc_fp32) else {
            panic!("FP32 Parakeet encoder not detected");
        };
        assert_eq!(m32.decoder_path.as_deref(), Some(dec_fp32.as_path()));
        assert_eq!(parakeet_quant_label(&enc_fp32).as_deref(), Some("FP32"));
        assert_eq!(
            m32.companion_bytes,
            "dec32".len() as u64
                + "extweights".len() as u64
                + "preproc".len() as u64
                + v3_vocab.len() as u64
                + PARAKEET_CONFIG_JSON.len() as u64
        );

        // v2 English-only vocab (1025 lines)
        let v2_dir = tempfile::tempdir().unwrap();
        write(v2_dir.path(), "config.json", PARAKEET_CONFIG_JSON);
        write(v2_dir.path(), "nemo128.onnx", "preproc");
        let v2_vocab: String = (0..1025).map(|i| format!("t{i} {i}\n")).collect();
        write(v2_dir.path(), "vocab.txt", &v2_vocab);
        let v2_enc = write(v2_dir.path(), "encoder-model.int8.onnx", "enc");
        write(v2_dir.path(), "decoder_joint-model.int8.onnx", "dec");
        let OnnxFileKind::Speech(v2) = classify_onnx_file(&v2_enc) else {
            panic!("v2 Parakeet encoder not detected");
        };
        assert_eq!(v2.multilingual, Some(false));
        assert_eq!(v2.languages(), ["en"]);

        // Missing matching decoder -> Incomplete
        let inc_dir = tempfile::tempdir().unwrap();
        write(inc_dir.path(), "config.json", PARAKEET_CONFIG_JSON);
        write(inc_dir.path(), "nemo128.onnx", "preproc");
        write(inc_dir.path(), "vocab.txt", &v2_vocab);
        let orphan_enc = write(inc_dir.path(), "encoder-model.fp16.onnx", "enc");
        assert!(matches!(
            classify_onnx_file(&orphan_enc),
            OnnxFileKind::Incomplete(_)
        ));
    }
}
