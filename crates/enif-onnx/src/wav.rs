//! 16-bit mono PCM output.

const BITS_PER_SAMPLE: u16 = 16;
const CHANNELS: u16 = 1;
const BYTES_PER_SAMPLE: u32 = (BITS_PER_SAMPLE / 8) as u32;
const PCM_FORMAT: u16 = 1;
const FMT_CHUNK_SIZE: u32 = 16;
/// RIFF header bytes counted in the RIFF size besides the data (`WAVE` + `fmt ` chunk + `data` header).
const RIFF_OVERHEAD: u32 = 36;
const HEADER_BYTES: usize = 44;

/// Float samples (-1..1) as little-endian signed 16-bit PCM.
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Float samples as a complete 16-bit mono WAV file.
pub fn wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data = pcm16(samples);
    let data_len = u32::try_from(data.len()).unwrap_or(u32::MAX);
    let mut out = Vec::with_capacity(HEADER_BYTES + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(RIFF_OVERHEAD.saturating_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&FMT_CHUNK_SIZE.to_le_bytes());
    out.extend_from_slice(&PCM_FORMAT.to_le_bytes());
    out.extend_from_slice(&CHANNELS.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * u32::from(CHANNELS) * BYTES_PER_SAMPLE).to_le_bytes());
    out.extend_from_slice(&(CHANNELS * BITS_PER_SAMPLE / 8).to_le_bytes());
    out.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_a_playable_header() {
        let w = wav(&[0.0, 1.0, -1.0, 2.0], 24_000);
        assert_eq!(w.len(), HEADER_BYTES + 8);
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([w[24], w[25], w[26], w[27]]), 24_000);
        assert_eq!(i16::from_le_bytes([w[46], w[47]]), i16::MAX);
        assert_eq!(i16::from_le_bytes([w[50], w[51]]), i16::MAX, "clipped");
    }
}
