//! Neural unknown-word G2P model from `g2p.json` + `g2p.npz` (port of `dizione/g2p.py`, Apache-2.0).
//!
//! Pure Rust forward pass (embedding + slot addition, optional residual 1D conv blocks with LayerNorm,
//! multi-layer bidirectional GRU, linear CTC output layer with greedy decoding). Parses `.npz` (ZIP
//! of NumPy `.npy` arrays) directly with the workspace `zip` crate.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use crate::EngineError;

#[derive(Debug, Deserialize)]
struct G2pSettings {
    letters: String,
    symbols: Vec<String>,
    convs: usize,
    layers: usize,
    slots: usize,
}

#[derive(Debug, Clone)]
struct Array {
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// Parses a single NumPy `.npy` buffer (v1.0 / v2.0 / v3.0, C-contiguous `<f4` or `<f8`).
fn parse_npy(bytes: &[u8], name: &str) -> Result<Array, EngineError> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(EngineError::Model(format!("{name}: invalid .npy magic")));
    }
    let major = bytes[6];
    let (header_len, header_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(EngineError::Model(format!("{name}: truncated .npy header")));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        _ => {
            return Err(EngineError::Model(format!(
                "{name}: unsupported .npy version {major}"
            )));
        }
    };
    let data_start = header_start
        .checked_add(header_len)
        .ok_or_else(|| EngineError::Model(format!("{name}: .npy header length overflow")))?;
    if data_start > bytes.len() {
        return Err(EngineError::Model(format!("{name}: truncated .npy header")));
    }
    let header = std::str::from_utf8(&bytes[header_start..data_start])
        .map_err(|e| EngineError::Model(format!("{name}: invalid UTF-8 header: {e}")))?;

    if header.contains("'fortran_order': True") || header.contains("\"fortran_order\": True") {
        return Err(EngineError::Model(format!(
            "{name}: Fortran-order .npy arrays are not supported"
        )));
    }
    let is_f4 = header.contains("'<f4'") || header.contains("\"<f4\"");
    let is_f8 = header.contains("'<f8'") || header.contains("\"<f8\"");
    if !is_f4 && !is_f8 {
        return Err(EngineError::Model(format!(
            "{name}: unsupported .npy dtype in header {header}"
        )));
    }

    let shape_pos = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| EngineError::Model(format!("{name}: missing shape in .npy header")))?;
    let after_shape = &header[shape_pos..];
    let open = after_shape
        .find('(')
        .ok_or_else(|| EngineError::Model(format!("{name}: malformed shape in .npy header")))?;
    let close = after_shape[open..]
        .find(')')
        .ok_or_else(|| EngineError::Model(format!("{name}: malformed shape in .npy header")))?;
    let inner = &after_shape[open + 1..open + close];
    let shape: Vec<usize> = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|e| EngineError::Model(format!("{name}: bad shape dim {s:?}: {e}")))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let elem_count: usize = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| EngineError::Model(format!("{name}: .npy shape element count overflow")))
    })?;
    let payload = &bytes[data_start..];
    let data = if is_f4 {
        let needed = elem_count
            .checked_mul(4)
            .ok_or_else(|| EngineError::Model(format!("{name}: .npy byte length overflow")))?;
        if payload.len() < needed {
            return Err(EngineError::Model(format!(
                "{name}: expected {needed} bytes of f32 data, got {}",
                payload.len()
            )));
        }
        payload[..needed]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    } else {
        let needed = elem_count
            .checked_mul(8)
            .ok_or_else(|| EngineError::Model(format!("{name}: .npy byte length overflow")))?;
        if payload.len() < needed {
            return Err(EngineError::Model(format!(
                "{name}: expected {needed} bytes of f64 data, got {}",
                payload.len()
            )));
        }
        payload[..needed]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c) as f32)
            .collect()
    };

    Ok(Array { shape, data })
}

/// Hard cap on any single uncompressed `.npy` entry inside `g2p.npz` (the real model is ~2 MiB total).
const MAX_NPZ_ENTRY_BYTES: u64 = 64 * 1024 * 1024;

fn load_npz(path: &Path) -> Result<HashMap<String, Array>, EngineError> {
    let file = std::fs::File::open(path)
        .map_err(|e| EngineError::Model(format!("opening {}: {e}", path.display())))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| EngineError::Model(format!("reading zip {}: {e}", path.display())))?;
    let mut arrays = HashMap::with_capacity(archive.len());
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| EngineError::Model(format!("{}: zip entry {i}: {e}", path.display())))?;
        if entry.is_dir() {
            continue;
        }
        let raw_name = entry
            .name()
            .map_err(|e| {
                EngineError::Model(format!("{}: zip entry {i} name: {e}", path.display()))
            })?
            .into_owned();
        if entry.size() > MAX_NPZ_ENTRY_BYTES {
            return Err(EngineError::Model(format!(
                "{}: zip entry {raw_name} exceeds {} byte limit",
                path.display(),
                MAX_NPZ_ENTRY_BYTES
            )));
        }
        let key = raw_name
            .strip_suffix(".npy")
            .unwrap_or(&raw_name)
            .to_string();
        let mut buf = Vec::with_capacity(entry.size().min(MAX_NPZ_ENTRY_BYTES) as usize);
        entry
            .take(MAX_NPZ_ENTRY_BYTES + 1)
            .read_to_end(&mut buf)
            .map_err(|e| {
                EngineError::Model(format!("{}: reading {raw_name}: {e}", path.display()))
            })?;
        if buf.len() as u64 > MAX_NPZ_ENTRY_BYTES {
            return Err(EngineError::Model(format!(
                "{}: zip entry {raw_name} exceeds {} byte limit",
                path.display(),
                MAX_NPZ_ENTRY_BYTES
            )));
        }
        arrays.insert(key, parse_npy(&buf, &raw_name)?);
    }
    Ok(arrays)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn layer_norm(x: &[f32], rows: usize, weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let width = weight.len();
    let mut out = vec![0.0_f32; x.len()];
    for t in 0..rows {
        let row = &x[t * width..(t + 1) * width];
        let mean = row.iter().copied().sum::<f32>() / width as f32;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
        let inv_std = 1.0 / (var + 1e-5_f32).sqrt();
        let dst = &mut out[t * width..(t + 1) * width];
        for i in 0..width {
            dst[i] = (row[i] - mean) * inv_std * weight[i] + bias[i];
        }
    }
    out
}

fn conv1d(x: &[f32], rows: usize, weight: &Array, bias: &[f32]) -> Vec<f32> {
    let out_ch = weight.shape[0];
    let in_ch = weight.shape[1];
    let kernel = weight.shape[2];
    let pad = kernel / 2;
    let mut out = vec![0.0_f32; rows * out_ch];
    for t in 0..rows {
        let dst = &mut out[t * out_ch..(t + 1) * out_ch];
        dst.copy_from_slice(bias);
        for k in 0..kernel {
            let src_t = t as isize + k as isize - pad as isize;
            if src_t < 0 || (src_t as usize) >= rows {
                continue;
            }
            let src = &x[src_t as usize * in_ch..(src_t as usize + 1) * in_ch];
            for (o, dst_val) in dst.iter_mut().enumerate().take(out_ch) {
                let mut sum = 0.0_f32;
                let w_base = o * in_ch * kernel;
                for (i, &s) in src.iter().enumerate().take(in_ch) {
                    sum += s * weight.data[w_base + i * kernel + k];
                }
                *dst_val += sum;
            }
        }
    }
    out
}

fn linear(x: &[f32], rows: usize, weight: &Array, bias: &[f32]) -> Vec<f32> {
    let out_dim = weight.shape[0];
    let in_dim = weight.shape[1];
    let mut out = vec![0.0_f32; rows * out_dim];
    for t in 0..rows {
        let src = &x[t * in_dim..(t + 1) * in_dim];
        let dst = &mut out[t * out_dim..(t + 1) * out_dim];
        for o in 0..out_dim {
            let w_row = &weight.data[o * in_dim..(o + 1) * in_dim];
            let mut sum = bias[o];
            for i in 0..in_dim {
                sum += src[i] * w_row[i];
            }
            dst[o] = sum;
        }
    }
    out
}

fn gru(
    x: &[f32],
    rows: usize,
    w_ih: &Array,
    w_hh: &Array,
    b_ih: &[f32],
    b_hh: &[f32],
    reverse: bool,
) -> Vec<f32> {
    let size = w_hh.shape[1];
    let inputs = linear(x, rows, w_ih, b_ih);
    let mut state = vec![0.0_f32; size];
    let mut recurrent = vec![0.0_f32; 3 * size];
    let mut out = vec![0.0_f32; rows * size];

    for step in 0..rows {
        let t = if reverse { rows - 1 - step } else { step };
        let inp = &inputs[t * 3 * size..(t + 1) * 3 * size];
        for o in 0..(3 * size) {
            let w_row = &w_hh.data[o * size..(o + 1) * size];
            let mut sum = b_hh[o];
            for i in 0..size {
                sum += w_row[i] * state[i];
            }
            recurrent[o] = sum;
        }
        for i in 0..size {
            let reset = sigmoid(inp[i] + recurrent[i]);
            let update = sigmoid(inp[size + i] + recurrent[size + i]);
            let cand = (inp[2 * size + i] + reset * recurrent[2 * size + i]).tanh();
            state[i] = (1.0 - update) * cand + update * state[i];
        }
        out[t * size..(t + 1) * size].copy_from_slice(&state);
    }
    out
}

struct ConvBlock {
    norm_w: Array,
    norm_b: Array,
    conv_w: Array,
    conv_b: Array,
}

struct GruDirection {
    w_ih: Array,
    w_hh: Array,
    b_ih: Array,
    b_hh: Array,
}

struct BiGruLayer {
    fwd: GruDirection,
    rev: GruDirection,
}

pub struct G2pModel {
    letters: HashMap<char, usize>,
    symbols: Vec<String>,
    slots: usize,
    embed: Array,
    slot: Array,
    convs: Vec<ConvBlock>,
    gru_layers: Vec<BiGruLayer>,
    out_w: Array,
    out_b: Array,
}

impl G2pModel {
    pub fn load(dir: &Path) -> Result<Self, EngineError> {
        let json_path = dir.join("g2p.json");
        let npz_path = dir.join("g2p.npz");
        let settings: G2pSettings =
            serde_json::from_slice(&std::fs::read(&json_path).map_err(|e| {
                EngineError::Model(format!("reading {}: {e}", json_path.display()))
            })?)
            .map_err(|e| EngineError::Model(format!("{}: {e}", json_path.display())))?;
        let mut weights = load_npz(&npz_path)?;
        let mut take = |name: &str| -> Result<Array, EngineError> {
            weights
                .remove(name)
                .ok_or_else(|| EngineError::Model(format!("g2p.npz missing array {name:?}")))
        };

        let embed = take("embed__weight")?;
        let slot = take("slot")?;
        let mut convs = Vec::with_capacity(settings.convs);
        for b in 0..settings.convs {
            convs.push(ConvBlock {
                norm_w: take(&format!("norms__{b}__weight"))?,
                norm_b: take(&format!("norms__{b}__bias"))?,
                conv_w: take(&format!("convs__{b}__weight"))?,
                conv_b: take(&format!("convs__{b}__bias"))?,
            });
        }
        let mut gru_layers = Vec::with_capacity(settings.layers);
        for l in 0..settings.layers {
            let fwd = GruDirection {
                w_ih: take(&format!("gru__weight_ih_l{l}"))?,
                w_hh: take(&format!("gru__weight_hh_l{l}"))?,
                b_ih: take(&format!("gru__bias_ih_l{l}"))?,
                b_hh: take(&format!("gru__bias_hh_l{l}"))?,
            };
            let rev = GruDirection {
                w_ih: take(&format!("gru__weight_ih_l{l}_reverse"))?,
                w_hh: take(&format!("gru__weight_hh_l{l}_reverse"))?,
                b_ih: take(&format!("gru__bias_ih_l{l}_reverse"))?,
                b_hh: take(&format!("gru__bias_hh_l{l}_reverse"))?,
            };
            gru_layers.push(BiGruLayer { fwd, rev });
        }
        let out_w = take("out__weight")?;
        let out_b = take("out__bias")?;

        let letters: HashMap<char, usize> = settings
            .letters
            .chars()
            .enumerate()
            .map(|(i, c)| (c, i + 1))
            .collect();

        validate_g2p_weights(
            &settings,
            letters.len(),
            &embed,
            &slot,
            &convs,
            &gru_layers,
            &out_w,
            &out_b,
        )?;

        Ok(Self {
            letters,
            symbols: settings.symbols,
            slots: settings.slots,
            embed,
            slot,
            convs,
            gru_layers,
            out_w,
            out_b,
        })
    }

    /// Reduces `word` to the letters the model knows (NFKD accents removed, outer apostrophes stripped).
    pub fn spellable(&self, word: &str) -> String {
        let filtered: String = word
            .to_lowercase()
            .nfkd()
            .filter(|c| self.letters.contains_key(c))
            .collect();
        filtered.trim_matches('\'').to_string()
    }

    /// Predicts CMUdict ARPABET symbols with stress digits for `word`.
    pub fn predict(&self, word: &str) -> Vec<String> {
        let word = self.spellable(word);
        if word.is_empty() {
            return Vec::new();
        }
        let ids: Vec<usize> = word.chars().map(|c| self.letters[&c]).collect();
        let width = self.embed.shape[1];
        let rows = ids.len() * self.slots;
        let mut x = vec![0.0_f32; rows * width];
        for (n, &id) in ids.iter().enumerate() {
            let emb = &self.embed.data[id * width..(id + 1) * width];
            for s in 0..self.slots {
                let sl = &self.slot.data[s * width..(s + 1) * width];
                let dst = &mut x[(n * self.slots + s) * width..(n * self.slots + s + 1) * width];
                for i in 0..width {
                    dst[i] = emb[i] + sl[i];
                }
            }
        }

        for block in &self.convs {
            let normed = layer_norm(&x, rows, &block.norm_w.data, &block.norm_b.data);
            let conv_out = conv1d(&normed, rows, &block.conv_w, &block.conv_b.data);
            for (dst, v) in x.iter_mut().zip(conv_out) {
                *dst += v.max(0.0);
            }
        }

        for layer in &self.gru_layers {
            let fwd = gru(
                &x,
                rows,
                &layer.fwd.w_ih,
                &layer.fwd.w_hh,
                &layer.fwd.b_ih.data,
                &layer.fwd.b_hh.data,
                false,
            );
            let rev = gru(
                &x,
                rows,
                &layer.rev.w_ih,
                &layer.rev.w_hh,
                &layer.rev.b_ih.data,
                &layer.rev.b_hh.data,
                true,
            );
            let hidden = layer.fwd.w_hh.shape[1];
            let mut next = vec![0.0_f32; rows * 2 * hidden];
            for t in 0..rows {
                next[t * 2 * hidden..t * 2 * hidden + hidden]
                    .copy_from_slice(&fwd[t * hidden..(t + 1) * hidden]);
                next[t * 2 * hidden + hidden..(t + 1) * 2 * hidden]
                    .copy_from_slice(&rev[t * hidden..(t + 1) * hidden]);
            }
            x = next;
        }

        let logits = linear(&x, rows, &self.out_w, &self.out_b.data);
        let labels = self.out_w.shape[0];
        let mut out = Vec::new();
        let mut prev = 0usize;
        for row in logits.chunks_exact(labels) {
            let mut best_label = 0usize;
            let mut best_val = row[0];
            for (idx, &val) in row.iter().enumerate().skip(1) {
                if val > best_val {
                    best_val = val;
                    best_label = idx;
                }
            }
            if best_label != prev && best_label != 0 {
                out.push(self.symbols[best_label - 1].clone());
            }
            prev = best_label;
        }
        out
    }
}

fn expect_shape(name: &str, actual: &[usize], expected: &[usize]) -> Result<(), EngineError> {
    if actual != expected {
        return Err(EngineError::Model(format!(
            "g2p.npz array {name:?} has shape {actual:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_g2p_weights(
    settings: &G2pSettings,
    letter_count: usize,
    embed: &Array,
    slot: &Array,
    convs: &[ConvBlock],
    gru_layers: &[BiGruLayer],
    out_w: &Array,
    out_b: &Array,
) -> Result<(), EngineError> {
    if settings.slots == 0 {
        return Err(EngineError::Model("g2p.json: slots must be > 0".into()));
    }
    if settings.symbols.is_empty() {
        return Err(EngineError::Model(
            "g2p.json: symbols must not be empty".into(),
        ));
    }
    if embed.shape.len() != 2 || embed.shape[0] <= letter_count || embed.shape[1] == 0 {
        return Err(EngineError::Model(format!(
            "g2p.npz embed__weight invalid shape {:?} for {letter_count} letters",
            embed.shape
        )));
    }
    let width = embed.shape[1];
    let slot_valid = (slot.shape == [settings.slots, width])
        || (slot.shape == [1, settings.slots, width])
        || (slot.data.len() == settings.slots.saturating_mul(width));
    if !slot_valid || slot.data.len() < settings.slots.saturating_mul(width) {
        return Err(EngineError::Model(format!(
            "g2p.npz slot has shape {:?}, expected [{}, {width}]",
            slot.shape, settings.slots
        )));
    }
    for (b, block) in convs.iter().enumerate() {
        expect_shape(
            &format!("norms__{b}__weight"),
            &block.norm_w.shape,
            &[width],
        )?;
        expect_shape(&format!("norms__{b}__bias"), &block.norm_b.shape, &[width])?;
        if block.conv_w.shape.len() != 3
            || block.conv_w.shape[0] != width
            || block.conv_w.shape[1] != width
            || block.conv_w.shape[2] == 0
        {
            return Err(EngineError::Model(format!(
                "g2p.npz convs__{b}__weight invalid shape {:?}",
                block.conv_w.shape
            )));
        }
        expect_shape(&format!("convs__{b}__bias"), &block.conv_b.shape, &[width])?;
    }
    let mut cur_dim = width;
    for (l, layer) in gru_layers.iter().enumerate() {
        for (suffix, dir) in [("", &layer.fwd), ("_reverse", &layer.rev)] {
            if dir.w_hh.shape.len() != 2 || dir.w_hh.shape[1] == 0 {
                return Err(EngineError::Model(format!(
                    "g2p.npz gru__weight_hh_l{l}{suffix} invalid shape {:?}",
                    dir.w_hh.shape
                )));
            }
            let hidden = dir.w_hh.shape[1];
            let gates = hidden
                .checked_mul(3)
                .ok_or_else(|| EngineError::Model("g2p.npz GRU hidden dim overflow".into()))?;
            expect_shape(
                &format!("gru__weight_ih_l{l}{suffix}"),
                &dir.w_ih.shape,
                &[gates, cur_dim],
            )?;
            expect_shape(
                &format!("gru__weight_hh_l{l}{suffix}"),
                &dir.w_hh.shape,
                &[gates, hidden],
            )?;
            expect_shape(
                &format!("gru__bias_ih_l{l}{suffix}"),
                &dir.b_ih.shape,
                &[gates],
            )?;
            expect_shape(
                &format!("gru__bias_hh_l{l}{suffix}"),
                &dir.b_hh.shape,
                &[gates],
            )?;
        }
        let fwd_h = layer.fwd.w_hh.shape[1];
        let rev_h = layer.rev.w_hh.shape[1];
        if fwd_h != rev_h {
            return Err(EngineError::Model(format!(
                "g2p.npz gru layer {l} forward/reverse hidden mismatch: {fwd_h} vs {rev_h}"
            )));
        }
        cur_dim = fwd_h
            .checked_mul(2)
            .ok_or_else(|| EngineError::Model("g2p.npz GRU output dim overflow".into()))?;
    }
    let expected_labels = settings.symbols.len() + 1;
    if out_w.shape.len() != 2
        || out_w.shape[0] == 0
        || out_w.shape[0] > expected_labels
        || out_w.shape[1] != cur_dim
    {
        return Err(EngineError::Model(format!(
            "g2p.npz out__weight invalid shape {:?} (expected [1..={expected_labels}, {cur_dim}])",
            out_w.shape
        )));
    }
    expect_shape("out__bias", &out_b.shape, &[out_w.shape[0]])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_npy_rejects_shape_overflow() {
        let header = format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, 4), }}",
            usize::MAX / 2 + 1
        );
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        assert!(parse_npy(&bytes, "bad.npy").is_err());
    }
}
