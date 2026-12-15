// Homepage simulation of the Enif GPU scheduler (see docs/scheduling.md).
// It replays the documented rules with example models and shortened timings:
// - requests for a loaded model start at once; others wait in one first-in, first-out queue;
// - the planner walks the queue oldest first and stops at the first model that does not fit,
//   so the oldest request decides the next swap;
// - a model loads on the smallest GPU with room; concurrent requests for it share one load;
// - to make room, idle models go before busy ones, least recently used first;
// - busy models finish their running requests before they unload; pinned models never unload.
(() => {
  'use strict';

  const root = document.querySelector('[data-sim]');
  if (!root) return;

  const TICK_MS = 100;
  const MAX_FRAME_MS = 250;
  const BUDGET_SHARE = 0.95;
  const LOAD_MS_PER_GIB = 170;
  const MIN_LOAD_MS = 700;
  const UNLOAD_MS = 450;
  const SEG_REMOVE_MS = 520;
  const AUTO_FIRST_DELAY_MS = 1200;
  const AUTO_MEAN_GAP_MS = 1450;
  const AUTO_MIN_GAP_MS = 380;
  const AUTO_MAX_QUEUE = 6;
  const SCENE_MS = 15000;
  const MAX_ROWS = 5;
  const SEEDED_SERVED = 428;
  const SEEDED_SWAPS = 37;
  const MAX_LOG = 3;
  const BURST_SIZE = 6;
  const BURST_GAP_MS = 110;
  const SPARK_MS = 620;
  const PIN_NOTE_EVERY_MS = 20000;
  const WAIT_NOTE_EVERY_MS = 6000;
  const MS_PER_SECOND = 1000;
  const PERCENT = 100;
  const LOCALE = document.documentElement.lang || undefined;

  const GPUS = [
    { id: 0, name: 'GPU 0', total: 24 },
    { id: 1, name: 'GPU 1', total: 16 },
  ];

  // Example models. Sizes are planned GPU memory in GiB; run is a [min, max] request time in ms.
  const MODELS = {
    qwen: { id: 'qwen3-coder-30b', label: 'qwen3-coder', kind: 'chat', size: 18.2, run: [2600, 4800] },
    gptoss: { id: 'gpt-oss-20b', label: 'gpt-oss-20b', kind: 'chat', size: 13.1, run: [2200, 4200] },
    gemma: { id: 'gemma-3-12b', label: 'gemma-3-12b', kind: 'chat', size: 8.6, run: [1800, 3400] },
    embed: { id: 'nomic-embed-text-v1.5', label: 'embed', kind: 'embed', size: 0.4, run: [120, 380] },
    rerank: { id: 'bge-reranker-v2-m3', label: 'rerank', kind: 'rerank', size: 0.7, run: [180, 480] },
    whisper: { id: 'whisper-large-v3-turbo', label: 'whisper', kind: 'speech', size: 1.7, run: [700, 1500], pinned: true },
    flux: { id: 'flux1-schnell', label: 'flux1-schnell', kind: 'image', size: 9.4, run: [2600, 4000] },
  };

  const CLIENTS = {
    agent: { name: 'Coding agent', endpoint: '/v1/messages', model: 'qwen' },
    chat: { name: 'Chat app', endpoint: '/v1/chat/completions', model: 'qwen' },
    vision: { name: 'Chat app', endpoint: '/v1/chat/completions', model: 'gemma' },
    research: { name: 'Research bot', endpoint: '/v1/chat/completions', model: 'gptoss' },
    rag: { name: 'RAG indexer', endpoint: '/v1/embeddings', model: 'embed' },
    search: { name: 'Search', endpoint: '/v1/rerank', model: 'rerank' },
    meeting: { name: 'Meeting notes', endpoint: '/v1/audio/transcriptions', model: 'whisper' },
    design: { name: 'Design tool', endpoint: '/v1/images/generations', model: 'flux' },
  };

  // Traffic moods that rotate so the GPUs have to swap models now and then.
  const SCENES = [
    { agent: 5, chat: 3, rag: 4, search: 2, meeting: 2, design: 1 },
    { design: 4, vision: 3, rag: 2, meeting: 2, chat: 1, agent: 1 },
    { research: 4, rag: 3, search: 3, meeting: 1, agent: 1 },
  ];

  const BUTTONS = { chat: 'chat', embed: 'rag', rerank: 'search', speech: 'meeting', image: 'design', big: 'research' };
  const BURST_ORDER = ['gemma', 'flux', 'gptoss', 'qwen'];

  // User-facing strings in one place so they can be translated.
  const number1 = new Intl.NumberFormat(LOCALE, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const integer = new Intl.NumberFormat(LOCALE, { maximumFractionDigits: 0 });
  const clock = new Intl.DateTimeFormat(LOCALE, { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
  const plural = new Intl.PluralRules(LOCALE);
  const duration = ms => (ms < MS_PER_SECOND ? `${integer.format(ms)} ms` : `${number1.format(ms / MS_PER_SECOND)} s`);
  const TEXT = {
    waiting: ms => `Waiting ${duration(ms)}`,
    running: 'Running',
    done: ms => `200 · ${duration(ms)}`,
    queue: n => (n === 0 ? 'Queue empty' : `${integer.format(n)} waiting`),
    use: (used, total) => `${number1.format(used)} / ${integer.format(total)} GiB`,
    segLoading: pct => `Loading ${integer.format(pct)}%`,
    segReady: 'Ready',
    segPinned: 'Pinned',
    segRunning: n => `${integer.format(n)} running`,
    segFinishing: n => `Finishing ${integer.format(n)}`,
    segUnloading: 'Unloading',
    models: n => (plural.select(n) === 'one' ? `${integer.format(n)} model` : `${integer.format(n)} models`),
    pause: 'Pause',
    play: 'Play',
    reducedNote: 'Auto-play is off because your system asks for reduced motion. Send a request to see the scheduler work.',
    log: {
      started: (gpus, total) => `Enif started with ${integer.format(gpus)} GPUs and ${integer.format(total)} GiB of GPU memory`,
      startup: (model, gpu) => `Loading ${model} on ${gpu}: pinned, loads at startup`,
      load: (model, gpu) => `Loading ${model} on ${gpu}, the smallest GPU with room`,
      ready: (model, ms, waiting) => (waiting === 0
        ? `${model} is ready after ${duration(ms)}`
        : plural.select(waiting) === 'one'
          ? `${model} is ready after ${duration(ms)}; the waiting request starts`
          : `${model} is ready after ${duration(ms)}; ${integer.format(waiting)} waiting requests start together`),
      unload: (victim, model) => `Unloading ${victim} for ${model}: idle and least recently used`,
      drain: (victim, running, model) => (plural.select(running) === 'one'
        ? `${victim} finishes its running request, then makes room for ${model}`
        : `${victim} finishes ${integer.format(running)} running requests, then makes room for ${model}`),
      drained: victim => `${victim} finished its requests and unloads`,
      pinned: model => `Kept ${model} loaded: it is pinned`,
      waits: model => `${model} waits for a model to finish its requests`,
      burst: (n, model) => `${integer.format(n)} requests for ${model} will share one load`,
    },
  };

  const $ = (selector, scope = root) => scope.querySelector(selector);
  const reqList = $('[data-sim-reqs]');
  const logList = $('[data-sim-log]');
  const queueBadge = $('[data-sim-queue]');
  const toggle = $('[data-sim-toggle]');
  const toggleLabel = $('[data-sim-toggle-label]');
  const controls = $('[data-sim-controls]');
  const note = document.querySelector('[data-sim-note]');
  const stats = Object.fromEntries([...root.querySelectorAll('[data-stat]')].map(el => [el.dataset.stat, el]));
  const gpuEls = [...root.querySelectorAll('[data-gpu]')].map(el => ({
    bar: $('[data-gpu-bar]', el),
    use: $('[data-gpu-use]', el),
    free: $('.gpu-free', el),
  }));
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // State --------------------------------------------------------------------
  let now = 0;
  let nextId = 1;
  let autoTraffic = !reducedMotion;
  let userPaused = false;
  let onScreen = true;
  let nextArrival = AUTO_FIRST_DELAY_MS;
  let sceneIndex = 0;
  let sceneEnds = SCENE_MS;
  let lastPinNote = -PIN_NOTE_EVERY_MS;
  let interacted = false;
  let seeding = false;
  let served = SEEDED_SERVED;
  let swaps = SEEDED_SWAPS;
  let loadOrder = 0;
  const queue = [];
  const requests = [];
  const models = Object.fromEntries(Object.entries(MODELS).map(([key, def]) => [key, {
    key, ...def, status: 'unloaded', gpu: null, active: 0, lastUsed: 0,
    loadStart: 0, loadMs: 0, unloadAt: 0, target: null, lastWaitNote: -WAIT_NOTE_EVERY_MS, seg: null,
  }]));
  const gpusBySize = [...GPUS].sort((a, b) => a.total - b.total);

  const rand = (min, max) => min + Math.random() * (max - min);
  const budget = gpu => gpu.total * BUDGET_SHARE;
  const onGpu = gpu => Object.values(models).filter(m => m.gpu === gpu.id && m.status !== 'unloaded');
  const used = gpu => onGpu(gpu).reduce((sum, m) => sum + m.size, 0);
  const pendingFree = gpu => onGpu(gpu).filter(m => m.status === 'draining' || m.status === 'unloading').reduce((sum, m) => sum + m.size, 0);
  const gpuName = id => GPUS[id].name;

  // Log ----------------------------------------------------------------------
  function log(text, at = Date.now()) {
    const li = document.createElement('li');
    const time = document.createElement('time');
    time.textContent = clock.format(at);
    const span = document.createElement('span');
    span.textContent = text;
    li.append(time, span);
    logList.prepend(li);
    while (logList.children.length > MAX_LOG) logList.lastElementChild.remove();
  }

  // Requests -----------------------------------------------------------------
  function addRow(req) {
    const li = document.createElement('li');
    li.className = `req k-${models[req.model].kind}`;
    const parts = [
      ['req-client', 'span', req.client.name],
      ['req-model', 'span', models[req.model].id],
      ['req-ep', 'code', req.client.endpoint],
      ['req-state', 'span', ''],
    ];
    for (const [cls, tag, text] of parts) {
      const el = document.createElement(tag);
      el.className = cls;
      el.textContent = text;
      li.append(el);
    }
    req.row = li;
    req.stateEl = li.lastElementChild;
    reqList.prepend(li);
    while (reqList.children.length > MAX_ROWS) {
      const old = reqList.lastElementChild;
      const owner = requests.find(r => r.row === old);
      if (owner) owner.row = null;
      old.remove();
    }
  }

  function createRequest(clientKey, { arrivedAgo = 0 } = {}) {
    const client = CLIENTS[clientKey];
    const req = { id: nextId++, client, model: client.model, arrived: now - arrivedAgo, state: 'queued', row: null, stateEl: null };
    requests.push(req);
    addRow(req);
    const model = models[req.model];
    if (model.status === 'ready') admit(req);
    else queue.push(req);
    return req;
  }

  function admit(req) {
    const model = models[req.model];
    req.state = 'running';
    req.ends = now + rand(...model.run);
    model.active += 1;
    model.lastUsed = now;
    const index = queue.indexOf(req);
    if (index >= 0) queue.splice(index, 1);
    flySpark(req, model);
  }

  function finish(req) {
    const model = models[req.model];
    req.state = 'done';
    req.total = now - req.arrived;
    served += 1;
    model.active -= 1;
    model.lastUsed = now;
    if (model.status === 'draining' && model.active === 0) {
      startUnload(model);
      log(TEXT.log.drained(model.id));
    }
  }

  // Scheduler ------------------------------------------------------------------
  function placeFor(model) {
    return gpusBySize.find(gpu => budget(gpu) - used(gpu) >= model.size) ?? null;
  }

  function startLoad(model, gpu, reason = TEXT.log.load) {
    model.status = 'loading';
    model.gpu = gpu.id;
    model.order = ++loadOrder;
    model.target = null;
    model.loadStart = now;
    model.loadMs = Math.max(MIN_LOAD_MS, model.size * LOAD_MS_PER_GIB);
    log(reason(model.id, gpu.name));
  }

  function finishLoad(model) {
    model.status = 'ready';
    model.lastUsed = now;
    const waiting = queue.filter(req => req.model === model.key);
    log(TEXT.log.ready(model.id, model.loadMs, waiting.length));
    for (const req of waiting) admit(req);
  }

  function startUnload(model) {
    model.status = 'unloading';
    model.unloadAt = now + UNLOAD_MS;
  }

  function evictionPlan(model) {
    let best = null;
    for (const gpu of gpusBySize) {
      if (budget(gpu) < model.size) continue;
      let free = budget(gpu) - used(gpu) + pendingFree(gpu);
      const candidates = onGpu(gpu)
        .filter(m => m.status === 'ready' && !m.pinned)
        .sort((a, b) => Number(a.active > 0) - Number(b.active > 0) || a.lastUsed - b.lastUsed);
      const victims = [];
      for (const candidate of candidates) {
        if (free >= model.size) break;
        victims.push(candidate);
        free += candidate.size;
      }
      if (free < model.size) continue;
      const busy = victims.filter(v => v.active > 0).length;
      const better = !best || busy < best.busy || (busy === best.busy && victims.length < best.victims.length);
      if (better) best = { gpu, victims, busy, skippedPinned: onGpu(gpu).some(m => m.pinned) };
    }
    return best;
  }

  function plan() {
    const seen = new Set();
    for (const req of [...queue]) {
      const model = models[req.model];
      if (seen.has(model.key)) continue;
      seen.add(model.key);
      if (model.status === 'ready') {
        for (const waiting of queue.filter(r => r.model === model.key)) admit(waiting);
        continue;
      }
      if (model.status !== 'unloaded') continue;
      const gpu = placeFor(model);
      if (gpu) {
        startLoad(model, gpu);
        continue;
      }
      // The oldest model that does not fit decides the next swap; nothing behind it may jump ahead.
      if (model.target !== null && pendingFree(GPUS[model.target]) > 0) break;
      const plan = evictionPlan(model);
      if (!plan) {
        if (now - model.lastWaitNote > WAIT_NOTE_EVERY_MS) {
          model.lastWaitNote = now;
          log(TEXT.log.waits(model.id));
        }
        break;
      }
      model.target = plan.gpu.id;
      swaps += plan.victims.length;
      for (const victim of plan.victims) {
        if (victim.active === 0) {
          startUnload(victim);
          log(TEXT.log.unload(victim.id, model.id));
        } else {
          victim.status = 'draining';
          log(TEXT.log.drain(victim.id, victim.active, model.id));
        }
      }
      if (plan.skippedPinned && plan.victims.length && now - lastPinNote > PIN_NOTE_EVERY_MS) {
        lastPinNote = now;
        const pinned = onGpu(plan.gpu).find(m => m.pinned);
        log(TEXT.log.pinned(pinned.id));
      }
      break;
    }
  }

  function step(dt) {
    now += dt;
    if (autoTraffic) {
      if (now >= sceneEnds) {
        sceneIndex = (sceneIndex + 1) % SCENES.length;
        sceneEnds = now + SCENE_MS;
      }
      if (now >= nextArrival) {
        if (queue.length < AUTO_MAX_QUEUE) createRequest(pickClient(SCENES[sceneIndex]));
        nextArrival = now + Math.max(AUTO_MIN_GAP_MS, -Math.log(1 - Math.random()) * AUTO_MEAN_GAP_MS);
      }
    }
    for (const model of Object.values(models)) {
      if (model.status === 'loading' && now - model.loadStart >= model.loadMs) finishLoad(model);
      if (model.status === 'unloading' && now >= model.unloadAt) {
        model.status = 'unloaded';
        model.gpu = null;
      }
    }
    for (const req of requests) {
      if (req.state === 'running' && now >= req.ends) finish(req);
    }
    plan();
    // Forget finished requests that are no longer shown.
    for (let i = requests.length - 1; i >= 0; i -= 1) {
      if (requests[i].state === 'done' && !requests[i].row) requests.splice(i, 1);
    }
  }

  function pickClient(weights) {
    const entries = Object.entries(weights);
    let roll = Math.random() * entries.reduce((sum, [, weight]) => sum + weight, 0);
    for (const [key, weight] of entries) {
      roll -= weight;
      if (roll <= 0) return key;
    }
    return entries[0][0];
  }

  // Rendering ----------------------------------------------------------------
  function segFor(model) {
    if (!model.seg) {
      const seg = document.createElement('div');
      seg.className = `seg k-${model.kind}`;
      seg.title = `${model.id} · ${number1.format(model.size)} GiB`;
      const name = document.createElement('span');
      name.className = 'seg-name';
      name.textContent = model.label;
      const meta = document.createElement('span');
      meta.className = 'seg-meta';
      seg.append(name, meta);
      model.seg = { el: seg, meta, gpu: null };
    }
    return model.seg;
  }

  function renderModels() {
    for (const model of Object.values(models)) {
      if (model.gpu === null) {
        if (model.seg && !model.seg.removing) {
          const { el } = model.seg;
          model.seg.removing = true;
          el.classList.add('is-gone');
          const seg = model.seg;
          setTimeout(() => {
            el.remove();
            if (model.seg === seg) model.seg = null;
          }, SEG_REMOVE_MS);
        }
        continue;
      }
      if (model.seg?.removing) {
        model.seg.el.remove();
        model.seg = null;
      }
      const seg = segFor(model);
      const gpu = GPUS[model.gpu];
      if (seg.gpu !== model.gpu) {
        gpuEls[model.gpu].bar.insertBefore(seg.el, gpuEls[model.gpu].free);
        seg.gpu = model.gpu;
      }
      seg.el.style.flexBasis = `${(model.size / gpu.total) * PERCENT}%`;
      const { classList } = seg.el;
      classList.toggle('is-loading', model.status === 'loading');
      classList.toggle('is-busy', model.status === 'ready' && model.active > 0);
      classList.toggle('is-ready', model.status === 'ready');
      classList.toggle('is-draining', model.status === 'draining' || model.status === 'unloading');
      classList.toggle('is-pinned', Boolean(model.pinned));
      let meta;
      if (model.status === 'loading') {
        const pct = Math.min(PERCENT, ((now - model.loadStart) / model.loadMs) * PERCENT);
        seg.el.style.setProperty('--p', `${pct}%`);
        meta = TEXT.segLoading(pct);
      } else if (model.status === 'draining') meta = TEXT.segFinishing(model.active);
      else if (model.status === 'unloading') meta = TEXT.segUnloading;
      else if (model.active > 0) meta = TEXT.segRunning(model.active);
      else meta = model.pinned ? TEXT.segPinned : TEXT.segReady;
      if (seg.meta.textContent !== meta) seg.meta.textContent = meta;
    }
    GPUS.forEach((gpu, i) => {
      const text = TEXT.use(used(gpu), gpu.total);
      if (gpuEls[i].use.textContent !== text) gpuEls[i].use.textContent = text;
    });
  }

  function renderRequests() {
    for (const req of requests) {
      if (!req.row) continue;
      req.row.classList.toggle('is-queued', req.state === 'queued');
      req.row.classList.toggle('is-running', req.state === 'running');
      req.row.classList.toggle('is-done', req.state === 'done');
      const text = req.state === 'queued' ? TEXT.waiting(now - req.arrived)
        : req.state === 'running' ? TEXT.running
          : TEXT.done(req.total);
      if (req.stateEl.textContent !== text) req.stateEl.textContent = text;
    }
    queueBadge.textContent = TEXT.queue(queue.length);
    queueBadge.classList.toggle('is-empty', queue.length === 0);
  }

  function renderStats() {
    const values = {
      served: integer.format(served),
      running: integer.format(Object.values(models).reduce((sum, m) => sum + m.active, 0)),
      loaded: TEXT.models(Object.values(models).filter(m => m.gpu !== null).length),
      swaps: integer.format(swaps),
    };
    for (const [key, el] of Object.entries(stats)) {
      if (el.textContent !== values[key]) el.textContent = values[key];
    }
  }

  function render() {
    renderModels();
    renderRequests();
    renderStats();
  }

  function flySpark(req, model) {
    if (seeding || reducedMotion || !req.row || !model.seg || !onScreen) return;
    const box = root.getBoundingClientRect();
    const from = req.row.getBoundingClientRect();
    const to = model.seg.el.getBoundingClientRect();
    if (!from.width || !to.width) return;
    const x1 = from.right - box.left - 18;
    const y1 = from.top - box.top + from.height / 2;
    const x2 = to.left - box.left + Math.min(to.width / 2, 36);
    const y2 = to.top - box.top + to.height / 2;
    const spark = document.createElement('span');
    spark.className = `spark k-${model.kind}`;
    root.append(spark);
    const animation = spark.animate([
      { transform: `translate(${x1}px, ${y1}px) scale(.6)`, opacity: 0 },
      { transform: `translate(${(x1 + x2) / 2}px, ${Math.min(y1, y2) - 18}px) scale(1)`, opacity: 1, offset: 0.5 },
      { transform: `translate(${x2}px, ${y2}px) scale(.5)`, opacity: 0 },
    ], { duration: SPARK_MS, easing: 'cubic-bezier(.3,.6,.3,1)' });
    animation.onfinish = () => spark.remove();
  }

  // Clock --------------------------------------------------------------------
  let timer = 0;
  let last = 0;
  function frame() {
    const t = performance.now();
    const dt = Math.min(MAX_FRAME_MS, t - last);
    last = t;
    step(dt);
    render();
  }
  function updateClock() {
    const run = !userPaused && onScreen && !document.hidden;
    if (run && !timer) {
      last = performance.now();
      timer = setInterval(frame, TICK_MS);
    } else if (!run && timer) {
      clearInterval(timer);
      timer = 0;
    }
    root.classList.toggle('is-paused', userPaused);
    toggleLabel.textContent = userPaused ? TEXT.play : TEXT.pause;
  }

  // Controls -----------------------------------------------------------------
  function markInteracted() {
    if (interacted) return;
    interacted = true;
    logList.setAttribute('aria-live', 'polite');
  }

  controls.addEventListener('click', event => {
    const button = event.target.closest('[data-send]');
    if (!button) return;
    markInteracted();
    if (userPaused) {
      userPaused = false;
      updateClock();
    }
    if (button.dataset.send === 'burst') {
      const key = BURST_ORDER.find(k => models[k].status === 'unloaded') ?? BURST_ORDER[0];
      const client = Object.keys(CLIENTS).find(c => CLIENTS[c].model === key);
      log(TEXT.log.burst(BURST_SIZE, models[key].id));
      for (let i = 0; i < BURST_SIZE; i += 1) setTimeout(() => { createRequest(client); render(); }, i * BURST_GAP_MS);
      return;
    }
    createRequest(BUTTONS[button.dataset.send]);
    render();
  });

  toggle.addEventListener('click', () => {
    markInteracted();
    userPaused = !userPaused;
    updateClock();
  });

  // Start from the same state as the static snapshot in the HTML, so nothing jumps.
  function seed() {
    seeding = true;
    root.classList.add('is-seeding');
    reqList.replaceChildren();
    for (const el of root.querySelectorAll('.seg')) el.remove();
    const place = (key, gpuId, status) => Object.assign(models[key], { status, gpu: gpuId, lastUsed: now, order: ++loadOrder });
    place('whisper', 1, 'ready');
    place('embed', 1, 'ready');
    place('rerank', 1, 'ready');
    place('qwen', 0, 'ready');
    const flux = place('flux', 1, 'loading');
    flux.loadMs = flux.size * LOAD_MS_PER_GIB;
    flux.loadStart = now - flux.loadMs * 0.6;
    const seeded = [
      ['search', 'done', 300],
      ['meeting', 'done', 900],
      ['chat', 'running', 1500],
      ['agent', 'running', 2600],
    ];
    for (const [clientKey, state, ms] of seeded) {
      const req = createRequest(clientKey);
      if (state === 'done') {
        Object.assign(req, { state: 'done', total: ms });
        models[req.model].active -= 1;
      } else {
        req.ends = now + ms;
      }
    }
    createRequest('design', { arrivedAgo: 600 });
    // The same three decisions as the static snapshot: flux1-schnell replaced gemma-3-12b on GPU 1.
    const at = Date.now() - flux.loadMs * 0.6;
    logList.replaceChildren();
    log(TEXT.log.pinned(models.whisper.id), at);
    log(TEXT.log.unload(models.gemma.id, flux.id), at);
    log(TEXT.log.load(flux.id, gpuName(1)), at);
  }

  // Read-only view for the 3D memory lanes in world.js.
  window.enifSim = {
    snapshot: () => ({
      models: Object.values(models).map(m => ({
        key: m.key, kind: m.kind, size: m.size, status: m.status, gpu: m.gpu, active: m.active,
        pinned: Boolean(m.pinned), order: m.order ?? 0,
        progress: m.status === 'loading' ? Math.min(1, (now - m.loadStart) / m.loadMs) : 1,
        label: `${m.label}|${number1.format(m.size)} GiB`,
      })),
      queue: queue.map(req => ({ kind: models[req.model].kind })),
    }),
  };

  seed();
  render();
  seeding = false;
  requestAnimationFrame(() => requestAnimationFrame(() => root.classList.remove('is-seeding')));
  toggle.hidden = false;
  controls.hidden = false;
  if (reducedMotion && note) note.textContent = TEXT.reducedNote;
  new IntersectionObserver(([entry]) => {
    onScreen = entry.isIntersecting;
    updateClock();
  }).observe(root);
  document.addEventListener('visibilitychange', updateClock);
  updateClock();
})();
