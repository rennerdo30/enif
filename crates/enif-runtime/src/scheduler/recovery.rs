use super::*;

pub(crate) fn is_oom(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    [
        "out of memory",
        "cuda_error_out_of_memory",
        "cudamalloc failed",
        "out_of_device_memory",
        "failed to allocate buffer",
        "failed to allocate cuda",
        "kiogpucommandbuffercallbackerroroutofmemory",
        "metal::buffer",
        "insufficient memory",
    ]
    .iter()
    .any(|m| lower.contains(m))
}

impl LoadRequest {
    pub(super) fn reduce_memory(&mut self) -> bool {
        if self.backend == enif_core::BackendPreference::Cpu
            || !self.preset.extra_args.is_empty()
            || self.preset.tensor_split.is_some()
        {
            return false;
        }
        use enif_core::ModelEngine::*;
        match self.model.engine {
            StableDiffusionCpp if !self.preset.sd_offload_to_cpu => {
                self.preset.sd_offload_to_cpu = true
            }
            LlamaCpp if self.preset.gpu_layers.is_none() => {
                self.preset.gpu_layers =
                    Some(self.model.block_count().unwrap_or(0).saturating_mul(3) / 4)
            }
            WhisperCpp if self.preset.gpu_layers.is_none() => self.preset.gpu_layers = Some(0),
            Onnx if self.model.onnx_uses_gpu(&self.preset, self.backend)
                && self.preset.gpu_layers.is_none() =>
            {
                self.preset.gpu_layers = Some(0)
            }
            Mlx => {
                if self.preset.mlx_kv_bits.is_none() {
                    self.preset.mlx_kv_bits = Some(4);
                } else if let Some(limit) = self.preset.mlx_cache_limit_mib
                    && limit > 256
                {
                    self.preset.mlx_cache_limit_mib = Some((limit / 2).max(256));
                } else {
                    return false;
                }
            }
            _ => return false,
        }
        true
    }
}

impl State {
    pub(super) fn retry_allowed(&mut self, id: &str, now: Instant) -> bool {
        let attempts = self.retries.entry(id.into()).or_default();
        attempts.retain(|t| now.duration_since(*t) < Duration::from_secs(300));
        if attempts.len() >= 2 {
            return false;
        }
        attempts.push_back(now);
        true
    }
}

impl Scheduler {
    pub fn close(&self) {
        self.inner.lock().closing = true;
        self.inner.notify.notify_waiters();
    }

    // Identify the actual child using its slot UUID. A normal unload or a new
    // generation can supersede a sample while we wait for the runtime lock.
    pub async fn recover(&self, config: &AppConfig, hw: &HardwareSnapshot) {
        let exited = self.inner.runtime.exited().await;
        let mut st = self.inner.lock();
        if st.closing {
            return;
        }
        let mut failed = vec![];
        for (id, e) in &mut st.models {
            let dead = exited.iter().find(|(slot, _)| Some(*slot) == e.slot);
            if !config.server.auto_recovery && e.oom {
                e.oom = false;
                self.inner.notify.notify_waiters();
            }
            if (e.oom || dead.is_some())
                && matches!(e.phase, ModelPhase::Ready | ModelPhase::Draining)
            {
                let oom = e.oom || dead.is_some_and(|(_, oom)| *oom);
                if e.in_flight == 0 {
                    failed.push((id.clone(), oom, dead.is_some()));
                }
            }
        }
        for (id, oom, dead) in failed {
            let enabled = config.server.auto_recovery && st.retry_allowed(&id, Instant::now());
            let generation = st.next_id;
            st.next_id += 1;
            let entry = st.models.get_mut(&id).unwrap();
            let Some((model, preset, backend)) = entry.recovery.clone() else {
                continue;
            };
            let mut req = LoadRequest {
                purpose: Purpose::User,
                backend,
                model,
                config: config.clone(),
                hw: hw.clone(),
                preset,
                vram_bytes: entry.vram_bytes,
                launch_limit: Some(entry.vram_bytes),
                reason: "Recovery".into(),
            };
            if !enabled || (oom && !req.reduce_memory()) {
                if !dead {
                    entry.oom = false;
                    st.record(
                        &id,
                        "Memory error, keeping live engine with current settings",
                    );
                    self.inner.notify.notify_waiters();
                    continue;
                }
                entry.phase = ModelPhase::Unloading;
                let previous = entry.generation;
                st.record(&id,"Engine stopped, recovery disabled, exhausted or explicit settings prevent offload");
                self.inner.clone().spawn_action(Action::Unload {
                    model_id: id,
                    generation: previous,
                });
                continue;
            }
            entry.phase = ModelPhase::Loading;
            entry.cancel = CancellationToken::new();
            entry.load_started = Some(Instant::now());
            entry.oom = false;
            entry.upstream = None;
            entry.slot = None;
            entry.generation = generation;
            entry.placement.recoveries += 1;
            entry.placement.health = None;
            entry.placement.measured.clear();
            let cancel = entry.cancel.clone();
            if oom {
                entry.key = req.key(entry.device.as_deref());
                entry.placement.profile = Profile::default();
                entry.placement.reason = "OOM offload".into();
                entry.recovery = Some((req.model.clone(), req.preset.clone(), req.backend));
            }
            st.record(
                &id,
                if oom {
                    "Recovering with CPU offload"
                } else {
                    "Engine exited, restarting"
                },
            );
            let inner = self.inner.clone();
            tokio::spawn(async move {
                let _ = inner.runtime.unload_model(&id).await;
                if inner
                    .lock()
                    .models
                    .get(&id)
                    .is_some_and(|e| e.generation == generation && e.phase == ModelPhase::Loading)
                {
                    inner.run_load(id, generation, req, cancel).await;
                } else {
                    inner.run_unload(id, generation).await;
                }
            });
        }
    }
}
