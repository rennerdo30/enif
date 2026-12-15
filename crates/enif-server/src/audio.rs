//! PCM helpers for voice calls: WAV reading and writing, and sample-rate conversion.

use std::f64::consts::PI;

const WAV_HEADER_MIN: usize = 12;
const CHUNK_HEADER: usize = 8;
const FMT_MIN: usize = 16;
const FORMAT_PCM: u16 = 1;
const FORMAT_FLOAT: u16 = 3;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const STREAMED_SIZE: u32 = u32::MAX;
const PCM16_BITS: u16 = 16;
const FLOAT32_BITS: u16 = 32;
const I16_SCALE: f32 = 32_768.0;
/// Taps on each side of the resampling kernel; enough for speech without audible ringing.
const KERNEL_HALF_WIDTH: usize = 16;
/// Pass band as a share of the lower Nyquist frequency, leaving room for the filter roll-off.
const CUTOFF_SHARE: f64 = 0.92;

/// Mono PCM16 audio.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Pcm {
    pub rate: u32,
    pub samples: Vec<i16>,
}

/// Reads a PCM16 or float32 WAV (mono or mixed down to mono), including streamed WAVs whose
/// data size is unknown.
pub(crate) fn read_wav(bytes: &[u8]) -> Option<Pcm> {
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
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    while pos + CHUNK_HEADER <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_at(pos + 4)?;
        let body = pos + CHUNK_HEADER;
        if id == b"fmt " && size as usize >= FMT_MIN {
            let mut format = u16_at(body)?;
            let channels = u16_at(body + 2)?;
            let rate = u32_at(body + 4)?;
            let bits = u16_at(body + 14)?;
            if format == FORMAT_EXTENSIBLE {
                format = if bits == FLOAT32_BITS {
                    FORMAT_FLOAT
                } else {
                    FORMAT_PCM
                };
            }
            fmt = Some((format, channels, rate, bits));
        } else if id == b"data" {
            let (format, channels, rate, bits) = fmt?;
            let available = bytes.len() - body;
            let len = if size == STREAMED_SIZE {
                available
            } else {
                (size as usize).min(available)
            };
            let data = &bytes[body..body + len];
            let channels = usize::from(channels.max(1));
            let frames: Vec<f32> = match (format, bits) {
                (FORMAT_PCM, PCM16_BITS) => data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from(i16::from_le_bytes(*b)) / I16_SCALE)
                    .collect(),
                (FORMAT_FLOAT, FLOAT32_BITS) => data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
                _ => return None,
            };
            let samples = frames
                .chunks_exact(channels)
                .map(|f| to_i16(f.iter().sum::<f32>() / channels as f32))
                .collect();
            return (rate > 0).then_some(Pcm { rate, samples });
        }
        pos = body + size as usize + (size as usize & 1);
    }
    None
}

fn to_i16(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16
}

/// A mono PCM16 WAV file.
pub(crate) fn write_wav(pcm: &Pcm) -> Vec<u8> {
    let data_len = (pcm.samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&FORMAT_PCM.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&pcm.rate.to_le_bytes());
    out.extend_from_slice(&(pcm.rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&PCM16_BITS.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in &pcm.samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Converts `pcm` to `rate` with a Hann-windowed sinc filter, which also removes the
/// frequencies the lower rate cannot hold.
pub(crate) fn resample(pcm: &Pcm, rate: u32) -> Pcm {
    if pcm.rate == rate || pcm.samples.is_empty() || rate == 0 {
        return Pcm {
            rate: if rate == 0 { pcm.rate } else { rate },
            samples: pcm.samples.clone(),
        };
    }
    let ratio = f64::from(rate) / f64::from(pcm.rate);
    // Cutoff relative to the input rate: below both Nyquist frequencies.
    let cutoff = CUTOFF_SHARE * ratio.min(1.0) * 0.5;
    let half = KERNEL_HALF_WIDTH as f64 / ratio.min(1.0);
    let out_len = (pcm.samples.len() as f64 * ratio).round() as usize;
    let input: Vec<f64> = pcm.samples.iter().map(|&s| f64::from(s)).collect();
    let mut samples = Vec::with_capacity(out_len);
    for n in 0..out_len {
        let center = n as f64 / ratio;
        let first = (center - half).ceil().max(0.0) as usize;
        let last = ((center + half).floor() as usize).min(input.len() - 1);
        let (mut acc, mut norm) = (0.0, 0.0);
        for (k, x) in input.iter().enumerate().take(last + 1).skip(first) {
            let t = k as f64 - center;
            let sinc = if t.abs() < f64::EPSILON {
                2.0 * cutoff
            } else {
                (2.0 * PI * cutoff * t).sin() / (PI * t)
            };
            let window = 0.5 + 0.5 * (PI * t / half).cos();
            let w = sinc * window;
            acc += x * w;
            norm += w;
        }
        let v = if norm.abs() > f64::EPSILON {
            acc / norm
        } else {
            0.0
        };
        samples.push(v.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
    }
    Pcm { rate, samples }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, hz: f64, seconds: f64) -> Pcm {
        let n = (f64::from(rate) * seconds) as usize;
        Pcm {
            rate,
            samples: (0..n)
                .map(|i| ((2.0 * PI * hz * i as f64 / f64::from(rate)).sin() * 10_000.0) as i16)
                .collect(),
        }
    }

    fn rms(s: &[i16]) -> f64 {
        (s.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / s.len() as f64).sqrt()
    }

    #[test]
    fn wav_round_trips() {
        let pcm = tone(24_000, 440.0, 0.1);
        assert_eq!(read_wav(&write_wav(&pcm)), Some(pcm));
        assert_eq!(read_wav(b"not a wav file at all"), None);
    }

    #[test]
    fn reads_float_and_stereo_wavs() {
        let mut b = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&FORMAT_FLOAT.to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&8_000u32.to_le_bytes());
        b.extend_from_slice(&64_000u32.to_le_bytes());
        b.extend_from_slice(&8u16.to_le_bytes());
        b.extend_from_slice(&32u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        for v in [0.5f32, 0.5, -0.25, -0.25] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let pcm = read_wav(&b).expect("float wav");
        assert_eq!(pcm.rate, 8_000);
        assert_eq!(pcm.samples, vec![16_384, -8_192]);
    }

    #[test]
    fn resampling_keeps_speech_and_removes_what_does_not_fit() {
        let speech = tone(44_100, 1_000.0, 0.5);
        let down = resample(&speech, 24_000);
        assert_eq!(down.rate, 24_000);
        assert_eq!(down.samples.len(), 12_000);
        let kept = rms(&down.samples[1_000..11_000]) / rms(&speech.samples);
        assert!((0.95..1.05).contains(&kept), "1 kHz kept at {kept}");

        // 15 kHz cannot exist at 24 kHz; it must be filtered, not folded down.
        let high = resample(&tone(44_100, 15_000.0, 0.5), 24_000);
        assert!(rms(&high.samples[1_000..11_000]) < 300.0);

        let up = resample(&tone(16_000, 300.0, 0.25), 24_000);
        assert_eq!(up.samples.len(), 6_000);
    }
}
