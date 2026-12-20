//! Pure-Rust TTS audio encoding, format transcoding, optional `ffmpeg` CLI AAC fallback,
//! and OpenAI SSE speech event framing.
//!
//! Supported output formats:
//! - `wav` (`audio/wav`) — lossless PCM16 RIFF/WAVE
//! - `pcm` (`audio/pcm`) — raw little-endian 16-bit PCM
//! - `flac` (`audio/flac`) — pure-Rust lossless FLAC via `flacenc` (Apache-2.0)
//! - `mp3` (`audio/mpeg`) — pure-Rust MPEG-1 Layer III CBR via `audio2mp3-core` (MIT OR Apache-2.0)
//! - `opus` (`audio/ogg`) — pure-Rust Opus via `rusty-opus` (BSD-3-Clause) muxed into Ogg via `ogg` (BSD-3-Clause)
//! - `aac` (`audio/aac`) — optional `ffmpeg` CLI pipe transcoding (strict fixed argv, zero shell,
//!   timeout guard), falling back cleanly to `audio/wav` when `ffmpeg` is unavailable or fails.

use std::io::Cursor;
use std::process::Stdio;
use std::time::Duration;

use audio2mp3_core::{Bitrate, EncoderConfig, Mp3Encoder};
use base64::Engine as _;
use bytes::Bytes;
use flacenc::bitsink::ByteSink;
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use flacenc::source::MemSource;
use ogg::{PacketWriteEndInfo, PacketWriter};
use rusty_opus::{Application, OpusEncoder};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

/// Maximum time allowed for an optional `ffmpeg` transcode before killing the child process.
const FFMPEG_TIMEOUT: Duration = Duration::from_secs(30);
/// Hard cap on input audio bytes accepted by `transcode_speech` and `ffmpeg` pipes.
const MAX_TRANSCODE_INPUT_BYTES: usize = 64 * 1024 * 1024;
/// Hard cap on stdout bytes read from an `ffmpeg` transcode child process.
const MAX_FFMPEG_OUTPUT_BYTES: usize = 64 * 1024 * 1024;
/// Default sample rate assumed if an upstream returns headerless raw PCM without rate metadata.
pub(crate) const DEFAULT_PCM_SAMPLE_RATE: u32 = 24_000;
/// Opus internal clock and Ogg Opus granule rate (RFC 7845).
const OPUS_SAMPLE_RATE: u32 = 48_000;
/// 20 ms Opus frame at 48 kHz.
const OPUS_FRAME_SAMPLES: usize = 960;
/// Conservative pre-skip in 48 kHz samples matching libopus VoIP framing (6.5 ms = 312 samples).
const OPUS_PRE_SKIP: u16 = 312;
/// Fixed Ogg logical bitstream serial number.
const OGG_SERIAL: u32 = 0x454E_4946; // "ENIF"
/// Default chunk size when framing complete WAV/PCM bytes into OpenAI SSE `speech.audio.delta` events.
pub(crate) const SSE_AUDIO_CHUNK_BYTES: usize = 16 * 1024;
/// Default MP3 CBR bitrate.
const MP3_BITRATE: Bitrate = Bitrate::Kbps128;
/// Default Opus target bitrate in bps.
const OPUS_BITRATE_BPS: i32 = 48_000;
/// Fixed WAV header overhead bytes.
const WAV_HEADER_MIN: usize = 12;
const CHUNK_HEADER: usize = 8;
const FMT_MIN: usize = 16;
const WAV_PCM_FORMAT: u16 = 1;
const WAV_FLOAT_FORMAT: u16 = 3;
const STREAMED_SIZE: u32 = u32::MAX;

/// Output formats understood by `/v1/audio/speech`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpeechFormat {
    Wav,
    Pcm,
    Flac,
    Mp3,
    Opus,
    Aac,
}

impl SpeechFormat {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wav" | "wave" => Some(Self::Wav),
            "pcm" | "l16" => Some(Self::Pcm),
            "flac" => Some(Self::Flac),
            "mp3" | "mpeg" => Some(Self::Mp3),
            "opus" | "ogg" => Some(Self::Opus),
            "aac" | "adts" => Some(Self::Aac),
            _ => None,
        }
    }

    pub(crate) fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
            Self::Flac => "audio/flac",
            Self::Mp3 => "audio/mpeg",
            Self::Opus => "audio/ogg",
            Self::Aac => "audio/aac",
        }
    }

    pub(crate) fn matches_content_type(self, ct: &str) -> bool {
        let lower = ct.to_ascii_lowercase();
        match self {
            Self::Wav => lower.contains("wav"),
            Self::Pcm => lower.contains("pcm") || lower.contains("l16"),
            Self::Flac => lower.contains("flac"),
            Self::Mp3 => lower.contains("mpeg") || lower.contains("mp3"),
            Self::Opus => lower.contains("ogg") || lower.contains("opus"),
            Self::Aac => lower.contains("aac"),
        }
    }
}

/// Streaming modes understood by `/v1/audio/speech`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamFormat {
    Audio,
    Sse,
}

impl StreamFormat {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "audio" => Some(Self::Audio),
            "sse" => Some(Self::Sse),
            _ => None,
        }
    }
}

/// Decoded interleaved 16-bit signed PCM audio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecodedAudio {
    pub(crate) sample_rate: u32,
    pub(crate) channels: u16,
    pub(crate) samples: Vec<i16>,
}

/// Errors produced by local audio encoders or the optional `ffmpeg` pipe.
#[derive(Debug, thiserror::Error)]
pub(crate) enum EncodeError {
    #[error("unsupported WAV or PCM input: {0}")]
    InvalidInput(&'static str),
    #[error("FLAC encoding failed: {0}")]
    Flac(String),
    #[error("MP3 encoding failed: {0}")]
    Mp3(String),
    #[error("Opus encoding failed: {0}")]
    Opus(String),
    #[error("ffmpeg transcode unavailable or failed: {0}")]
    Ffmpeg(String),
}

/// Parses a RIFF/WAVE payload containing 16-bit integer PCM or 32-bit IEEE float PCM.
pub(crate) fn parse_wav(bytes: &[u8]) -> Option<DecodedAudio> {
    if bytes.len() < WAV_HEADER_MIN || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let u16_at = |i: usize| {
        bytes
            .get(i..i + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let u32_at = |i: usize| {
        bytes
            .get(i..i + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };

    let mut pos = WAV_HEADER_MIN;
    let mut format_tag = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;

    while pos + CHUNK_HEADER <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_at(pos + 4)?;
        let body = pos + CHUNK_HEADER;
        if id == b"fmt " && size as usize >= FMT_MIN {
            format_tag = u16_at(body)?;
            channels = u16_at(body + 2)?;
            sample_rate = u32_at(body + 4)?;
            bits_per_sample = u16_at(body + 14)?;
        } else if id == b"data" {
            if channels == 0 || sample_rate == 0 {
                return None;
            }
            let available = bytes.len() - body;
            let len = if size == STREAMED_SIZE {
                available
            } else {
                (size as usize).min(available)
            };
            let data = &bytes[body..body + len];
            let samples = match (format_tag, bits_per_sample) {
                (WAV_PCM_FORMAT, 16) => {
                    let (chunks, _) = data.as_chunks::<2>();
                    chunks.iter().map(|c| i16::from_le_bytes(*c)).collect()
                }
                (WAV_FLOAT_FORMAT, 32) => {
                    let (chunks, _) = data.as_chunks::<4>();
                    chunks
                        .iter()
                        .map(|c| {
                            let v = f32::from_le_bytes(*c);
                            let clamped = if v.is_finite() {
                                v.clamp(-1.0, 1.0)
                            } else {
                                0.0
                            };
                            (clamped * f32::from(i16::MAX)) as i16
                        })
                        .collect()
                }
                _ => return None,
            };
            return Some(DecodedAudio {
                sample_rate,
                channels,
                samples,
            });
        }
        let step = size.checked_add(size & 1)? as usize;
        pos = body.checked_add(step)?;
    }
    None
}

/// Interprets raw little-endian 16-bit signed PCM bytes as [`DecodedAudio`].
pub(crate) fn parse_pcm16(bytes: &[u8], sample_rate: u32, channels: u16) -> DecodedAudio {
    let (chunks, _) = bytes.as_chunks::<2>();
    let samples = chunks.iter().map(|c| i16::from_le_bytes(*c)).collect();
    DecodedAudio {
        sample_rate: sample_rate.max(1),
        channels: channels.max(1),
        samples,
    }
}

/// Serializes [`DecodedAudio`] as little-endian 16-bit signed PCM bytes.
pub(crate) fn to_pcm16_bytes(audio: &DecodedAudio) -> Vec<u8> {
    let mut out = Vec::with_capacity(audio.samples.len() * 2);
    for &s in &audio.samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Serializes [`DecodedAudio`] as a complete RIFF/WAVE 16-bit PCM file.
pub(crate) fn to_wav_bytes(audio: &DecodedAudio) -> Vec<u8> {
    let data_len = u32::try_from(audio.samples.len().saturating_mul(2)).unwrap_or(u32::MAX);
    let block_align = audio.channels.saturating_mul(2);
    let byte_rate = audio.sample_rate.saturating_mul(u32::from(block_align));
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.saturating_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&WAV_PCM_FORMAT.to_le_bytes());
    out.extend_from_slice(&audio.channels.to_le_bytes());
    out.extend_from_slice(&audio.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in &audio.samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Downmixes >2 channels to stereo, leaving mono and stereo intact.
fn normalize_channels(audio: &DecodedAudio) -> (u16, Vec<i16>) {
    let ch = usize::from(audio.channels.max(1));
    if ch <= 2 {
        return (ch as u16, audio.samples.clone());
    }
    let frames = audio.samples.len() / ch;
    let mut out = Vec::with_capacity(frames * 2);
    for frame in audio.samples.chunks_exact(ch) {
        out.push(frame[0]);
        out.push(frame[1]);
    }
    (2, out)
}

/// Lanczos-3 lobe count for windowed-sinc resampling.
const LANCZOS_A: f64 = 3.0;

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Resamples interleaved i16 PCM from `src_rate` to `dst_rate` using a Lanczos-3 windowed-sinc
/// filter with anti-aliasing bandwidth scaling on downsampling.
fn resample_i16(samples: &[i16], channels: u16, src_rate: u32, dst_rate: u32) -> Vec<i16> {
    let ch = usize::from(channels.max(1));
    if src_rate == dst_rate || samples.is_empty() || src_rate == 0 || dst_rate == 0 {
        return samples.to_vec();
    }
    let src_frames = samples.len() / ch;
    if src_frames == 0 {
        return Vec::new();
    }
    let dst_frames = ((src_frames as u64) * u64::from(dst_rate)) / u64::from(src_rate);
    let dst_frames = usize::try_from(dst_frames.max(1)).unwrap_or(src_frames);
    let mut out = Vec::with_capacity(dst_frames * ch);
    let step = f64::from(src_rate) / f64::from(dst_rate);
    // Bandwidth scale <= 1.0 stretches the low-pass kernel when downsampling to suppress aliasing.
    let scale = (f64::from(dst_rate) / f64::from(src_rate)).min(1.0);
    let support = LANCZOS_A / scale;
    let mut acc = vec![0.0f64; ch];

    for i in 0..dst_frames {
        let center = (i as f64) * step;
        let start = (center - support).ceil().max(0.0) as usize;
        let end = ((center + support).floor() as usize).min(src_frames - 1);
        acc.fill(0.0);
        let mut weight_sum = 0.0f64;

        for k in start..=end {
            let x = ((k as f64) - center) * scale;
            if x.abs() >= LANCZOS_A {
                continue;
            }
            let w = sinc(x) * sinc(x / LANCZOS_A);
            weight_sum += w;
            let base = k * ch;
            for (c, slot) in acc.iter_mut().enumerate() {
                *slot += f64::from(samples[base + c]) * w;
            }
        }

        let inv = if weight_sum.abs() > 1e-12 {
            1.0 / weight_sum
        } else {
            0.0
        };
        for &sum in &acc {
            let v = sum * inv;
            out.push(v.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
        }
    }
    out
}

/// Encodes [`DecodedAudio`] losslessly to FLAC using pure-Rust `flacenc` (Apache-2.0).
pub(crate) fn encode_flac(audio: &DecodedAudio) -> Result<Vec<u8>, EncodeError> {
    if audio.samples.is_empty() || audio.channels == 0 || audio.sample_rate == 0 {
        return Err(EncodeError::InvalidInput("empty audio buffer"));
    }
    let channels = usize::from(audio.channels);
    if channels > 8 {
        return Err(EncodeError::InvalidInput(
            "FLAC supports at most 8 channels",
        ));
    }
    let samples_i32: Vec<i32> = audio.samples.iter().map(|&s| i32::from(s)).collect();
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| EncodeError::Flac(format!("{e:?}")))?;
    let source = MemSource::from_samples(&samples_i32, channels, 16, audio.sample_rate as usize);
    let stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| EncodeError::Flac(format!("{e:?}")))?;
    let mut sink = ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| EncodeError::Flac(format!("{e:?}")))?;
    Ok(sink.into_inner())
}

/// Chooses the nearest MPEG-1 Layer III sample rate (32, 44.1, or 48 kHz).
fn mp3_target_rate(src_rate: u32) -> u32 {
    match src_rate {
        32_000 | 44_100 | 48_000 => src_rate,
        11_025 | 22_050 => 44_100,
        _ => 48_000,
    }
}

/// Encodes [`DecodedAudio`] to MPEG-1 Layer III (CBR 128 kbps) using pure-Rust `audio2mp3-core`.
pub(crate) fn encode_mp3(audio: &DecodedAudio) -> Result<Vec<u8>, EncodeError> {
    if audio.samples.is_empty() || audio.channels == 0 || audio.sample_rate == 0 {
        return Err(EncodeError::InvalidInput("empty audio buffer"));
    }
    let (channels, normalized) = normalize_channels(audio);
    let target_rate = mp3_target_rate(audio.sample_rate);
    let pcm = resample_i16(&normalized, channels, audio.sample_rate, target_rate);
    let mut encoder = Mp3Encoder::new(EncoderConfig {
        sample_rate: target_rate,
        channels: channels as u8,
        bitrate: MP3_BITRATE,
    })
    .map_err(|e| EncodeError::Mp3(format!("{e:?}")))?;
    let mut out = Vec::new();
    encoder
        .encode(&pcm, &mut out)
        .map_err(|e| EncodeError::Mp3(format!("{e:?}")))?;
    encoder
        .flush(&mut out)
        .map_err(|e| EncodeError::Mp3(format!("{e:?}")))?;
    Ok(out)
}

/// Encodes [`DecodedAudio`] into an RFC 7845 Ogg Opus stream using pure-Rust `rusty-opus` and `ogg`.
pub(crate) fn encode_opus_ogg(audio: &DecodedAudio) -> Result<Vec<u8>, EncodeError> {
    if audio.samples.is_empty() || audio.channels == 0 || audio.sample_rate == 0 {
        return Err(EncodeError::InvalidInput("empty audio buffer"));
    }
    let (channels, normalized) = normalize_channels(audio);
    let ch = usize::from(channels);
    if audio.samples.len() < ch {
        return Err(EncodeError::InvalidInput(
            "audio buffer shorter than one frame",
        ));
    }
    let pcm_48k = resample_i16(&normalized, channels, audio.sample_rate, OPUS_SAMPLE_RATE);
    let total_frames_48k = pcm_48k.len() / ch;
    if total_frames_48k == 0 {
        return Err(EncodeError::InvalidInput(
            "audio buffer shorter than one frame",
        ));
    }
    let pcm_f32: Vec<f32> = pcm_48k
        .iter()
        .map(|&s| f32::from(s) / f32::from(i16::MAX))
        .collect();

    let mut encoder = OpusEncoder::new(OPUS_SAMPLE_RATE as i32, ch, Application::Voip)
        .map_err(|e| EncodeError::Opus(format!("{e:?}")))?;
    encoder.bitrate_bps = OPUS_BITRATE_BPS;

    let mut cursor = Cursor::new(Vec::<u8>::new());
    let mut writer = PacketWriter::new(&mut cursor);

    // RFC 7845 §5.1 Identification Header (`OpusHead`).
    let mut head = Vec::with_capacity(19);
    head.extend_from_slice(b"OpusHead");
    head.push(1); // version
    head.push(channels as u8);
    head.extend_from_slice(&OPUS_PRE_SKIP.to_le_bytes());
    head.extend_from_slice(&audio.sample_rate.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes()); // output gain (0 dB)
    head.push(0); // mapping family 0 (mono / stereo)
    writer
        .write_packet(head, OGG_SERIAL, PacketWriteEndInfo::EndPage, 0)
        .map_err(|e| EncodeError::Opus(format!("writing OpusHead: {e}")))?;

    // RFC 7845 §5.2 Comment Header (`OpusTags`).
    let vendor = b"enif";
    let mut tags = Vec::with_capacity(16 + vendor.len());
    tags.extend_from_slice(b"OpusTags");
    tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    tags.extend_from_slice(vendor);
    tags.extend_from_slice(&0u32.to_le_bytes()); // 0 user comments
    writer
        .write_packet(tags, OGG_SERIAL, PacketWriteEndInfo::EndPage, 0)
        .map_err(|e| EncodeError::Opus(format!("writing OpusTags: {e}")))?;

    let frame_len = OPUS_FRAME_SAMPLES * ch;
    let mut frame_buf = vec![0.0f32; frame_len];
    let mut pkt_buf = [0u8; 4000];
    let mut offset_frames = 0usize;
    let mut granule: u64 = 0;

    while offset_frames < total_frames_48k {
        let start = offset_frames * ch;
        let remaining_samples = pcm_f32.len() - start;
        let copy_len = remaining_samples.min(frame_len);
        frame_buf.fill(0.0);
        frame_buf[..copy_len].copy_from_slice(&pcm_f32[start..start + copy_len]);
        let encoded_len = encoder
            .encode(&frame_buf, OPUS_FRAME_SAMPLES, &mut pkt_buf)
            .map_err(|e| EncodeError::Opus(format!("{e:?}")))?;
        offset_frames += OPUS_FRAME_SAMPLES;
        let is_last = offset_frames >= total_frames_48k;
        granule = if is_last {
            (total_frames_48k as u64).saturating_add(u64::from(OPUS_PRE_SKIP))
        } else {
            granule.saturating_add(OPUS_FRAME_SAMPLES as u64)
        };
        let end_info = if is_last {
            PacketWriteEndInfo::EndStream
        } else {
            PacketWriteEndInfo::NormalPacket
        };
        writer
            .write_packet(
                pkt_buf[..encoded_len].to_vec(),
                OGG_SERIAL,
                end_info,
                granule,
            )
            .map_err(|e| EncodeError::Opus(format!("writing Ogg packet: {e}")))?;
    }

    Ok(cursor.into_inner())
}

/// Transcodes WAV bytes to AAC (ADTS) via an optional `ffmpeg` executable using strict fixed argv
/// lists and stdin/stdout pipes (zero shell invocation, zero temp files, timeout guard).
pub(crate) async fn encode_aac_with_ffmpeg(
    wav_bytes: &[u8],
    ffmpeg_bin: &str,
) -> Result<Vec<u8>, EncodeError> {
    if wav_bytes.len() > MAX_TRANSCODE_INPUT_BYTES {
        return Err(EncodeError::Ffmpeg("input exceeds transcode limit".into()));
    }
    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "wav",
        "-i",
        "pipe:0",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-f",
        "adts",
        "pipe:1",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .kill_on_drop(true);

    let mut child = cmd
        .spawn()
        .map_err(|e| EncodeError::Ffmpeg(format!("failed to start {ffmpeg_bin}: {e}")))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| EncodeError::Ffmpeg("stdin pipe unavailable".into()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| EncodeError::Ffmpeg("stdout pipe unavailable".into()))?;
    let input = wav_bytes.to_vec();
    let write_task = tokio::spawn(async move {
        let _ = stdin.write_all(&input).await;
        let _ = stdin.shutdown().await;
    });

    let read_and_wait = async {
        let mut out = Vec::new();
        stdout
            .take((MAX_FFMPEG_OUTPUT_BYTES as u64).saturating_add(1))
            .read_to_end(&mut out)
            .await
            .map_err(|e| EncodeError::Ffmpeg(e.to_string()))?;
        if out.len() > MAX_FFMPEG_OUTPUT_BYTES {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return Err(EncodeError::Ffmpeg("output exceeds transcode limit".into()));
        }
        let status = child
            .wait()
            .await
            .map_err(|e| EncodeError::Ffmpeg(e.to_string()))?;
        if !status.success() || out.is_empty() {
            return Err(EncodeError::Ffmpeg(format!("exited with status {status}")));
        }
        Ok(out)
    };

    let result = tokio::time::timeout(FFMPEG_TIMEOUT, read_and_wait).await;
    write_task.abort();
    match result {
        Ok(res) => res,
        Err(_) => Err(EncodeError::Ffmpeg("timed out".into())),
    }
}

/// Transcodes a local TTS response (`audio/wav` or `audio/pcm`) into `requested`.
/// Runs pure-Rust encoders on Tokio's blocking pool and falls back cleanly to WAV (`audio/wav`)
/// or the upstream PCM when input exceeds bounds or encoding fails.
pub(crate) async fn transcode_speech(
    bytes: Bytes,
    upstream_content_type: &str,
    requested: SpeechFormat,
) -> (Bytes, &'static str) {
    if requested.matches_content_type(upstream_content_type) {
        return (bytes, requested.content_type());
    }

    let is_pcm = upstream_content_type.to_ascii_lowercase().contains("pcm");
    if bytes.len() > MAX_TRANSCODE_INPUT_BYTES {
        tracing::warn!(
            size_bytes = bytes.len(),
            limit_bytes = MAX_TRANSCODE_INPUT_BYTES,
            target = requested.content_type(),
            "speech transcode skipped: input exceeds size cap"
        );
        return (bytes, if is_pcm { "audio/pcm" } else { "audio/wav" });
    }

    if requested == SpeechFormat::Aac {
        let wav_input = if is_pcm {
            let raw = bytes.clone();
            match tokio::task::spawn_blocking(move || {
                let decoded = parse_pcm16(&raw, DEFAULT_PCM_SAMPLE_RATE, 1);
                Bytes::from(to_wav_bytes(&decoded))
            })
            .await
            {
                Ok(w) => w,
                Err(_) => return (bytes, "audio/pcm"),
            }
        } else {
            bytes.clone()
        };
        return match encode_aac_with_ffmpeg(&wav_input, "ffmpeg").await {
            Ok(out) => (Bytes::from(out), requested.content_type()),
            Err(err) => {
                tracing::warn!("{err}; falling back to audio/wav");
                (wav_input, "audio/wav")
            }
        };
    }

    let raw = bytes.clone();
    let encoded = tokio::task::spawn_blocking(move || {
        let decoded = if is_pcm {
            Some(parse_pcm16(&raw, DEFAULT_PCM_SAMPLE_RATE, 1))
        } else {
            parse_wav(&raw)
        };
        let decoded = decoded?;
        let out = match requested {
            SpeechFormat::Wav => (
                Bytes::from(to_wav_bytes(&decoded)),
                requested.content_type(),
            ),
            SpeechFormat::Pcm => (
                Bytes::from(to_pcm16_bytes(&decoded)),
                requested.content_type(),
            ),
            SpeechFormat::Flac => match encode_flac(&decoded) {
                Ok(out) => (Bytes::from(out), requested.content_type()),
                Err(err) => {
                    tracing::warn!("{err}; falling back to audio/wav");
                    (Bytes::from(to_wav_bytes(&decoded)), "audio/wav")
                }
            },
            SpeechFormat::Mp3 => match encode_mp3(&decoded) {
                Ok(out) => (Bytes::from(out), requested.content_type()),
                Err(err) => {
                    tracing::warn!("{err}; falling back to audio/wav");
                    (Bytes::from(to_wav_bytes(&decoded)), "audio/wav")
                }
            },
            SpeechFormat::Opus => match encode_opus_ogg(&decoded) {
                Ok(out) => (Bytes::from(out), requested.content_type()),
                Err(err) => {
                    tracing::warn!("{err}; falling back to audio/wav");
                    (Bytes::from(to_wav_bytes(&decoded)), "audio/wav")
                }
            },
            SpeechFormat::Aac => unreachable!(),
        };
        Some(out)
    })
    .await;

    match encoded {
        Ok(Some(res)) => res,
        _ => {
            tracing::warn!(
                upstream_ct = upstream_content_type,
                target = requested.content_type(),
                "speech transcode skipped: upstream audio is not supported WAV/PCM"
            );
            (bytes, if is_pcm { "audio/pcm" } else { "audio/wav" })
        }
    }
}

/// Formats one OpenAI `speech.audio.delta` SSE event carrying base64-encoded audio bytes.
pub(crate) fn sse_audio_delta_event(audio_bytes: &[u8]) -> String {
    let encoded = base64::engine::general_purpose::STANDARD.encode(audio_bytes);
    let payload = json!({
        "type": "speech.audio.delta",
        "audio": encoded,
    });
    format!("data: {payload}\n\n")
}

/// Formats the final OpenAI `speech.audio.done` SSE event.
pub(crate) fn sse_audio_done_event(input_tokens: u64, output_tokens: u64) -> String {
    let payload = json!({
        "type": "speech.audio.done",
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens.saturating_add(output_tokens),
        },
    });
    format!("data: {payload}\n\n")
}

/// Splits complete audio bytes into OpenAI `speech.audio.delta` SSE events followed by `speech.audio.done`.
#[cfg(test)]
pub(crate) fn audio_to_sse_bytes(
    audio_bytes: &[u8],
    chunk_size: usize,
    input_chars: usize,
) -> Bytes {
    let step = chunk_size.max(1024);
    let mut out = String::new();
    for chunk in audio_bytes.chunks(step) {
        out.push_str(&sse_audio_delta_event(chunk));
    }
    let input_tokens = (input_chars / 4).max(usize::from(input_chars > 0)) as u64;
    let output_tokens = (audio_bytes.len() / 512) as u64;
    out.push_str(&sse_audio_done_event(input_tokens, output_tokens));
    Bytes::from(out)
}

/// Lazily streams `audio_bytes` as OpenAI `speech.audio.delta` SSE events followed by
/// `speech.audio.done` without allocating the full base64 transcript up front.
pub(crate) fn audio_to_sse_stream(
    audio_bytes: Bytes,
    chunk_size: usize,
    input_chars: usize,
) -> impl futures_util::Stream<Item = Result<Bytes, std::convert::Infallible>> + Send + 'static {
    let step = chunk_size.max(1024);
    let total_len = audio_bytes.len();
    let input_tokens = (input_chars / 4).max(usize::from(input_chars > 0)) as u64;
    let output_tokens = (total_len / 512) as u64;
    futures_util::stream::unfold(
        (audio_bytes, 0usize, false),
        move |(buf, offset, done)| async move {
            if done {
                return None;
            }
            if offset < buf.len() {
                let end = offset.saturating_add(step).min(buf.len());
                let event = sse_audio_delta_event(&buf[offset..end]);
                Some((Ok(Bytes::from(event)), (buf, end, false)))
            } else {
                let event = sse_audio_done_event(input_tokens, output_tokens);
                Some((Ok(Bytes::from(event)), (buf, offset, true)))
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_audio(sample_rate: u32, seconds: f32) -> DecodedAudio {
        let len = (sample_rate as f32 * seconds) as usize;
        let samples: Vec<i16> = (0..len)
            .map(|i| {
                let t = (i as f32) / (sample_rate as f32);
                ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 12_000.0) as i16
            })
            .collect();
        DecodedAudio {
            sample_rate,
            channels: 1,
            samples,
        }
    }

    #[test]
    fn encodes_valid_flac() {
        let audio = sine_audio(24_000, 0.25);
        let flac = encode_flac(&audio).expect("FLAC encode");
        assert!(flac.len() > 42, "FLAC unexpectedly short: {}", flac.len());
        assert_eq!(&flac[..4], b"fLaC");
    }

    #[test]
    fn encodes_valid_mp3_from_24khz() {
        let audio = sine_audio(24_000, 0.5);
        let mp3 = encode_mp3(&audio).expect("MP3 encode");
        assert!(mp3.len() > 100, "MP3 unexpectedly short: {}", mp3.len());
        // MPEG-1 Layer III frame sync: 11 set bits (0xFF followed by 0xE0..=0xFF).
        assert_eq!(mp3[0], 0xFF);
        assert_eq!(mp3[1] & 0xE0, 0xE0);
    }

    #[test]
    fn encodes_valid_ogg_opus_from_24khz() {
        let audio = sine_audio(24_000, 0.5);
        let ogg_opus = encode_opus_ogg(&audio).expect("Opus/Ogg encode");
        assert!(
            ogg_opus.len() > 100,
            "Ogg Opus unexpectedly short: {}",
            ogg_opus.len()
        );
        assert_eq!(&ogg_opus[..4], b"OggS");
        assert!(ogg_opus.windows(8).any(|w| w == b"OpusHead"));
        assert!(ogg_opus.windows(8).any(|w| w == b"OpusTags"));
    }

    #[tokio::test]
    async fn ffmpeg_missing_binary_returns_error_and_falls_back_to_wav() {
        let audio = sine_audio(24_000, 0.1);
        let wav = to_wav_bytes(&audio);
        let err = encode_aac_with_ffmpeg(&wav, "enif-nonexistent-ffmpeg-binary-xyz").await;
        assert!(matches!(err, Err(EncodeError::Ffmpeg(_))));

        // Also test transcode_speech round-trip for flac/mp3/opus/pcm.
        let (flac_bytes, flac_ct) =
            transcode_speech(Bytes::from(wav.clone()), "audio/wav", SpeechFormat::Flac).await;
        assert_eq!(flac_ct, "audio/flac");
        assert_eq!(&flac_bytes[..4], b"fLaC");

        let (mp3_bytes, mp3_ct) =
            transcode_speech(Bytes::from(wav.clone()), "audio/wav", SpeechFormat::Mp3).await;
        assert_eq!(mp3_ct, "audio/mpeg");
        assert_eq!(mp3_bytes[0], 0xFF);

        let (opus_bytes, opus_ct) =
            transcode_speech(Bytes::from(wav.clone()), "audio/wav", SpeechFormat::Opus).await;
        assert_eq!(opus_ct, "audio/ogg");
        assert_eq!(&opus_bytes[..4], b"OggS");

        let (pcm_bytes, pcm_ct) =
            transcode_speech(Bytes::from(wav), "audio/wav", SpeechFormat::Pcm).await;
        assert_eq!(pcm_ct, "audio/pcm");
        assert_eq!(pcm_bytes.len(), audio.samples.len() * 2);
    }

    #[test]
    fn frames_openai_sse_speech_events() {
        let payload = vec![1u8, 2, 3, 4, 5];
        let sse = audio_to_sse_bytes(&payload, 1024, 20);
        let text = std::str::from_utf8(&sse).expect("utf8");
        let events: Vec<serde_json::Value> = text
            .split("\n\n")
            .filter_map(|block| block.strip_prefix("data: "))
            .map(|json_str| serde_json::from_str(json_str).expect("valid json"))
            .collect();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["type"], "speech.audio.delta");
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(events[0]["audio"].as_str().expect("base64 audio"))
            .expect("decode");
        assert_eq!(decoded, payload);
        assert_eq!(events[1]["type"], "speech.audio.done");
        assert!(events[1]["usage"]["input_tokens"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn parses_wav_round_trip() {
        let orig = sine_audio(16_000, 0.1);
        let wav = to_wav_bytes(&orig);
        let parsed = parse_wav(&wav).expect("parse wav");
        assert_eq!(parsed, orig);
    }

    #[test]
    fn opus_rejects_audio_shorter_than_one_frame() {
        let short_stereo = DecodedAudio {
            sample_rate: 24_000,
            channels: 2,
            samples: vec![123],
        };
        assert!(matches!(
            encode_opus_ogg(&short_stereo),
            Err(EncodeError::InvalidInput(_))
        ));
    }

    #[test]
    fn windowed_sinc_resampler_preserves_frequency_and_bounds() {
        // 1 kHz sine at 24 kHz upsampled to 48 kHz.
        let src_rate = 24_000u32;
        let dst_rate = 48_000u32;
        let freq = 1_000.0f64;
        let src_frames = 2_400usize;
        let src: Vec<i16> = (0..src_frames)
            .map(|i| {
                let t = (i as f64) / f64::from(src_rate);
                ((2.0 * std::f64::consts::PI * freq * t).sin() * 20_000.0).round() as i16
            })
            .collect();
        let out = resample_i16(&src, 1, src_rate, dst_rate);
        assert_eq!(out.len(), src_frames * 2);

        // Trim filter edges (32 samples) and compare against ideal 1 kHz sine at 48 kHz + DFT bins.
        let slice = &out[32..out.len() - 32];
        let mut max_err = 0.0f64;
        let mut in_band = 0.0f64;
        let mut alias_sum = 0.0f64;
        for (idx, &s) in slice.iter().enumerate() {
            let i = idx + 32;
            let t = (i as f64) / f64::from(dst_rate);
            let ideal = (2.0 * std::f64::consts::PI * freq * t).sin() * 20_000.0;
            max_err = max_err.max((f64::from(s) - ideal).abs());
            in_band += f64::from(s) * (2.0 * std::f64::consts::PI * freq * t).sin();
            alias_sum += f64::from(s) * (2.0 * std::f64::consts::PI * 23_000.0 * t).sin();
        }
        assert!(
            max_err < 200.0,
            "Lanczos-3 upsampled 1 kHz tone should stay close to ideal sine (max_err={max_err:.1})"
        );
        assert!(
            alias_sum.abs() * 100.0 < in_band.abs(),
            "mirror alias energy at 23 kHz must be strongly attenuated"
        );

        // Full-scale stereo step clamps cleanly to i16 range and keeps channels distinct.
        let mut stereo = Vec::with_capacity(200);
        for i in 0..100 {
            let v = if i % 2 == 0 { i16::MAX } else { i16::MIN };
            stereo.push(v);
            stereo.push(0);
        }
        let stereo_out = resample_i16(&stereo, 2, 24_000, 48_000);
        assert_eq!(stereo_out.len(), 400);
        for frame in stereo_out.as_chunks::<2>().0 {
            assert_eq!(frame[1], 0, "silent right channel must remain silent");
        }
    }
}
