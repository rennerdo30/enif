use super::*;
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Placement {
    pub device: Option<String>,
    pub reason: String,
    pub measured: BTreeMap<String, u64>,
    pub profile: Profile,
    pub recoveries: u32,
    pub health: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Profile {
    pub peak_bytes: u64,
    pub load_ms: u64,
    pub latency_ms: u64,
    pub tokens_per_sec: Option<f64>,
    pub requests: u64,
    pub updated: i64,
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub(super) struct Demand {
    pub count: u64,
    pub last: i64,
    pub interval: u64,
}

#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Knowledge {
    pub profiles: HashMap<String, Profile>,
    pub demand: HashMap<String, Demand>,
    #[serde(skip)]
    pub path: Option<PathBuf>,
}
fn smooth(old: u64, new: u64) -> u64 {
    if old == 0 {
        new
    } else {
        old.saturating_mul(3).saturating_add(new) / 4
    }
}
impl LoadRequest {
    pub(super) fn key(&self, device: Option<&str>) -> String {
        let mut preset = self.preset.clone();
        preset.cuda_device = device.map(str::to_owned);
        preset.keep_loaded = false;
        preset.load_on_startup = false;
        let group = if device.is_some() {
            String::new()
        } else {
            self.hw
                .gpus
                .iter()
                .map(|g| {
                    format!(
                        "{}-{}",
                        g.details.cuda_uuid.as_ref().unwrap_or(&g.name),
                        g.vram_total_bytes
                    )
                })
                .collect::<Vec<_>>()
                .join(",")
        };
        let dev_tag = device.unwrap_or("");
        format!(
            "{}|{}|{}|{dev_tag}|{group}",
            crate::manager::learned_key(&self.model.id, self.backend, &preset),
            self.model.total_bytes,
            self.model.engine.short_name()
        )
    }
    pub(super) fn cost(&self, st: &State, device: Option<&str>) -> (u64, Option<u64>) {
        let Some(p) = st.knowledge.profiles.get(&self.key(device)) else {
            return (self.vram_bytes, None);
        };
        let bytes = if p.peak_bytes > 0 {
            p.peak_bytes.saturating_add(p.peak_bytes / 20)
        } else {
            self.vram_bytes
        };
        // Compare the cost of starting and serving a short response. Utility
        // engines report request latency instead of token throughput.
        let serve = p
            .tokens_per_sec
            .filter(|v| *v > 0.)
            .map_or(p.latency_ms, |t| (64000. / t) as u64);
        (
            bytes,
            (p.requests >= 2).then(|| p.load_ms.saturating_add(serve)),
        )
    }
}

impl Knowledge {
    pub(super) fn remember(&mut self, entry: &ModelEntry) {
        if self.profiles.len() >= 2048
            && !self.profiles.contains_key(&entry.key)
            && let Some(oldest) = self
                .profiles
                .iter()
                .min_by_key(|(_, v)| v.updated)
                .map(|(k, _)| k.clone())
        {
            self.profiles.remove(&oldest);
        }
        self.profiles
            .insert(entry.key.clone(), entry.placement.profile.clone());
    }
}

impl Scheduler {
    pub fn open_profiles(&self, path: PathBuf) {
        let mut data: Knowledge = std::fs::read(&path)
            .ok()
            .and_then(|v| serde_json::from_slice(&v).ok())
            .unwrap_or_default();
        data.path = Some(path);
        self.inner.lock().knowledge = data;
    }
    pub fn flush_profiles(&self) -> std::io::Result<()> {
        let _write = self.inner.writer.lock().unwrap_or_else(|e| e.into_inner());
        let data = self.inner.lock().knowledge.clone();
        if let Some(path) = &data.path {
            enif_core::write_private_file(path, &serde_json::to_vec(&data)?)?;
        }
        Ok(())
    }
    pub fn measure(&self, slots: &[LoadedSlotInfo], usage: &enif_hw::ProcessMemory) {
        let mut st = self.inner.lock();
        let State {
            models, knowledge, ..
        } = &mut *st;
        for slot in slots {
            let Some(e) = models
                .get_mut(&slot.model_id)
                .filter(|e| e.slot == Some(slot.slot_id))
            else {
                continue;
            };
            let Some(pid) = slot.pid else { continue };
            e.placement.measured = usage.devices.get(&pid).cloned().unwrap_or_default();
            if let Some(&bytes) = usage.totals.get(&pid).filter(|b| **b > 0) {
                e.placement.profile.peak_bytes = e.placement.profile.peak_bytes.max(bytes);
                e.vram_bytes = e.vram_bytes.max(bytes);
                knowledge.remember(e);
            }
        }
    }
    pub fn observe(
        &self,
        id: &str,
        generation: u64,
        success: bool,
        error: Option<&str>,
        ms: u64,
        tps: Option<f64>,
    ) {
        let mut st = self.inner.lock();
        let State {
            models, knowledge, ..
        } = &mut *st;
        let Some(entry) = models.get_mut(id).filter(|e| e.generation == generation) else {
            return;
        };
        if !success {
            entry.oom |= error.is_some_and(is_oom);
            return;
        }
        let p = &mut entry.placement.profile;
        let now = chrono::Utc::now().timestamp();
        p.updated = now;
        p.requests = p.requests.saturating_add(1);
        p.latency_ms = smooth(p.latency_ms, ms);
        if let Some(t) = tps.filter(|v| v.is_finite() && *v > 0.) {
            p.tokens_per_sec = Some(p.tokens_per_sec.map_or(t, |old| 0.75 * old + 0.25 * t));
        }
        knowledge.remember(entry);
        if knowledge.demand.len() >= 2048 {
            knowledge
                .demand
                .retain(|_, d| now.saturating_sub(d.last) < 86400);
            if knowledge.demand.len() >= 2048 && !knowledge.demand.contains_key(id) {
                return;
            }
        }
        let d = knowledge.demand.entry(id.into()).or_default();
        let elapsed = now.saturating_sub(d.last);
        if !(0..=3600).contains(&elapsed) {
            *d = Demand::default()
        } else if elapsed > 0 {
            d.interval = smooth(d.interval, elapsed as u64);
        }
        d.last = now;
        d.count = d.count.saturating_add(1);
    }
}

pub(super) fn loaded(entry: &mut ModelEntry, elapsed: Duration) {
    let p = &mut entry.placement.profile;
    p.load_ms = smooth(p.load_ms, elapsed.as_millis() as u64);
    p.updated = chrono::Utc::now().timestamp();
}
