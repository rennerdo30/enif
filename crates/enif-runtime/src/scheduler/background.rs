use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Purpose {
    User,
    Predict,
    Check,
}

impl State {
    fn quiet(&self) -> bool {
        !self.closing
            && self.queue.is_empty()
            && self.models.values().all(|e| {
                e.phase == ModelPhase::Ready
                    && !e.oom
                    && e.in_flight == 0
                    && (e.purpose == Purpose::Check
                        || e.last_used.elapsed() >= Duration::from_secs(10))
            })
    }
    fn due(&self, id: &str, now: i64) -> Option<u64> {
        let d = self.knowledge.demand.get(id)?;
        let age = now.checked_sub(d.last)?;
        // One opportunity before the next expected request, never chase a stale burst.
        if d.count < 3 || !(10..=1800).contains(&d.interval) || age < 0 {
            return None;
        }
        let delta = d.interval.saturating_sub(age as u64);
        if age as u64 > d.interval + 10 || delta > 30 {
            return None;
        }
        Some(delta)
    }
}
impl LoadRequest {
    pub(super) fn has_headroom(&self) -> bool {
        let free = match &self.preset.cuda_device {
            Some(id) => self
                .hw
                .gpus
                .iter()
                .find(|g| g.details.cuda_uuid.as_ref() == Some(id))
                .map_or(0, |g| g.vram_free_bytes),
            None => self.hw.available_vram_bytes(),
        };
        let ram = self.hw.ram_available_bytes;
        self.model.total_bytes <= ram.saturating_sub(ram / 4)
            && self.vram_bytes <= free.saturating_sub(free / 10)
    }
}
impl Scheduler {
    pub fn closed(&self) -> bool {
        self.inner.lock().closing
    }

    pub fn predicted(&self, models: &[LocalModel]) -> Option<String> {
        let st = self.inner.lock();
        if !st.quiet() || st.models.values().any(|e| e.purpose != Purpose::User) {
            return None;
        }
        let now = chrono::Utc::now().timestamp();
        models
            .iter()
            .filter(|m| {
                !st.models.contains_key(&m.id)
                    && !st.deferred.get(&m.id).is_some_and(|t| *t > Instant::now())
            })
            .filter_map(|m| Some((st.due(&m.id, now)?, m.id.clone())))
            .min()
            .map(|(_, id)| id)
    }

    /// A temporary ticket shares the normal planner's exact admission checks.
    /// It cannot queue behind, drain or evict another model.
    pub fn spare_load(
        &self,
        model: &LocalModel,
        config: &AppConfig,
        hw: &HardwareSnapshot,
        check: bool,
    ) -> bool {
        if !config.server.jit_load
            || !(if check {
                config.server.automatic_health_checks
            } else {
                config.server.predictive_loading
            })
        {
            return false;
        }
        let Some(binary) = discover_runtime_for(model.engine, config, hw) else {
            return false;
        };
        let preset = config.preset_for(&model.id);
        if !preset.extra_args.is_empty() {
            return false;
        }
        let limits = Limits::from_config(config, hw);
        let vram_bytes = self
            .inner
            .runtime
            .learned_vram(&model.id, binary.backend, &preset)
            .unwrap_or_else(|| {
                planned_local_vram_bytes(
                    model,
                    &preset,
                    binary.backend,
                    limits.vram_budget.unwrap_or_else(|| hw.total_vram_bytes()),
                    hw.ram_available_bytes,
                )
            });
        let request = LoadRequest {
            purpose: if check {
                Purpose::Check
            } else {
                Purpose::Predict
            },
            reason: String::new(),
            backend: binary.backend,
            config: config.clone(),
            model: model.clone(),
            hw: hw.clone(),
            preset,
            launch_limit: None,
            vram_bytes,
        };
        let mut st = self.inner.lock();
        if !st.quiet()
            || st.models.contains_key(&model.id)
            || st.models.values().any(|e| e.purpose != Purpose::User)
        {
            return false;
        }
        st.deferred.retain(|_, until| *until > Instant::now());
        if st.deferred.contains_key(&model.id) {
            return false;
        }
        st.limits = limits;
        let id = st.next_id;
        st.next_id += 1;
        st.queue.push_back(Ticket {
            id,
            model_id: model.id.clone(),
            request,
            enqueued: Instant::now(),
            priority: RequestPriority::Low,
            client_key: None,
            failure: None,
        });
        let mut actions = Vec::new();
        self.inner.plan_locked(&mut st, &mut actions);
        st.queue.pop_back();
        st.deferred
            .insert(model.id.clone(), Instant::now() + Duration::from_secs(300));
        let Some(action) = actions.pop() else {
            return false;
        };
        st.record(
            &model.id,
            if check {
                "Idle engine check"
            } else {
                "Preloading for expected demand"
            },
        );
        drop(st);
        self.inner.clone().spawn_action(action);
        true
    }

    pub fn probe(&self, id: &str) -> Option<Lease> {
        let mut st = self.inner.lock();
        if !st.quiet() {
            return None;
        }
        let e = st.models.get_mut(id)?;
        let upstream = e.upstream.clone()?;
        e.in_flight += 1;
        Some(Lease {
            probe: true,
            task: e.task,
            generation: e.generation,
            model_id: id.into(),
            inner: self.inner.clone(),
            upstream,
        })
    }

    pub fn release_checks(&self) {
        let mut st = self.inner.lock();
        let State { models, queue, .. } = &mut *st;
        for (id, e) in models {
            if e.purpose == Purpose::Check
                && !e.pinned
                && e.in_flight == 0
                && e.phase == ModelPhase::Ready
                && !queue.iter().any(|t| t.model_id == *id)
            {
                e.phase = ModelPhase::Unloading;
                self.inner.clone().spawn_action(Action::Unload {
                    model_id: id.clone(),
                    generation: e.generation,
                });
            }
        }
    }
}
impl Lease {
    pub fn interrupted(&self) -> bool {
        let st = self.inner.lock();
        st.closing
            || !st.queue.is_empty()
            || !st
                .models
                .get(&self.model_id)
                .is_some_and(|e| e.generation == self.generation)
            || st.models.iter().any(|(id, e)| {
                e.in_flight > usize::from(id == &self.model_id) || e.phase != ModelPhase::Ready
            })
    }

    pub fn report_probe(&self, result: &str, oom: bool) {
        let mut st = self.inner.lock();
        if let Some(e) = st
            .models
            .get_mut(&self.model_id)
            .filter(|e| e.generation == self.generation)
        {
            e.placement.health = Some(result.to_owned());
            e.oom |= oom;
            st.record(&self.model_id, format!("Inference check · {result}"));
        }
    }
}
