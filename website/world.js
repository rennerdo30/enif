// Enif homepage world. Scrolling flies one camera through a single WebGL scene with bloom:
// a holographic GPU under the Enif star, five model worlds around one endpoint, GPU memory driven
// live by the scheduler simulation, a mixture-of-experts tower, a cluster, the product screens and
// finally the Enif star itself. theme.js adds the `world` class only when motion is allowed and
// WebGL 2 exists; without it, or if anything here fails, the page stays a readable document.

const root = document.documentElement;
const VENDOR_URL = './vendor/three-0.187.0.min.js';

const TAU = Math.PI * 2;
const FOV = 50;
const TRAVEL_FOV = 66;
const DWELL = 0.72;
const SCROLL_EASE = 4.5;
const PARALLAX = 0.9;
const PARALLAX_EASE = 3;
const MAX_PIXEL_RATIO = 1.5;
const MAX_FRAME_S = 0.05;
const WIDE_ASPECT = 1.15;
const FRAME_SHIFT = 0.3;
const POINT_SCALE = 0.32;
const BLOOM_STRENGTH = 0.9;
const BLOOM_RADIUS = 0.45;
const BLOOM_THRESHOLD = 0.3;
const SCHED_SCALE = 0.62;
const FOG_DENSITY = 0.0065;
const VISIBLE_RANGE = 0.95;
const TRAIL = 7;
const TRAIL_STEP = 0.0065;
const API_STEPS = 5;
const COPY_IN = [0, 0.05];
const HUD_IN = [0.1, 0.18];
const OUT = [0.62, 0.7];
const TRAVEL_LIFT = 7;
// In-page links land where a chapter's headline and panel are fully visible.
const ANCHOR_P = 0.22; // just after the panel fades in, still on the first API endpoint
const LAST_ANCHOR_P = 0.6;
const TALL_MARGIN_PX = 24; // the pinned stage's extra top and bottom padding (style.css)
const MIN_LABEL_OPACITY = 0.02;
// World labels fade out where they would show through a chapter's headline or glass panel, or run
// into a label placed before them. Higher priority places first.
const LABEL_PANEL_MARGIN_PX = 10;
const LABEL_GAP_PX = 4;
const LABEL_HYSTERESIS_PX = 6;
const LABEL_COVER_EASE = 12;
const LABEL_HIDE_EASE = 40; // a label sliding under a panel goes before it can be read through the glass
const BLOCK_LABEL_PRIORITY = 1;
const ACTIVE_LABEL_PRIORITY = 2;

const PALETTE = {
  dark: {
    bg: '#03050a', chat: '#6fa8ff', embed: '#b896ff', rerank: '#3fd5c4', speech: '#f7aa4a', image: '#ff80b1',
    gold: '#ffd36a', white: '#eef3ff', edge: '#5b8ae6', glass: '#0e2044', red: '#ff5d6c', star: '#cdd8ff',
  },
  light: {
    bg: '#edf2f9', chat: '#2c6ce0', embed: '#7a4ed8', rerank: '#0b857d', speech: '#b86605', image: '#c4306c',
    gold: '#b47406', white: '#1d3a8a', edge: '#3d64c4', glass: '#c3d1ec', red: '#c42c3f', star: '#7d93c9',
  },
};
const KINDS = ['chat', 'embed', 'rerank', 'speech', 'image'];
const KIND_LABELS = {
  chat: ['Chat', '/v1/chat/completions'],
  embed: ['Embeddings', '/v1/embeddings'],
  rerank: ['Rerank', '/v1/rerank'],
  speech: ['Speech to text', '/v1/audio/transcriptions'],
  image: ['Images', '/v1/images/generations'],
};

// Scene centres along the flight path.
const CENTER = {
  hero: [0, 0, 0],
  api: [0, -2, -72],
  scheduler: [44, 0, -136],
  moe: [0, 2, -204],
  cluster: [-42, 0, -262],
  screens: [0, 0.6, -336],
  star: [0, 0, -446],
};
// Camera position and look-at target when a chapter starts (from) and when it is done (to).
const CAMERA = {
  hero: { from: [[-2.4, 2.4, 20.5], CENTER.hero], to: [[1.4, 4, 16], CENTER.hero] },
  api: { from: [[17, 7, -50], CENTER.api], to: [[-16, 5, -52], CENTER.api] },
  scheduler: { from: [[35, 11, -118], CENTER.scheduler], to: [[53, 9, -117], CENTER.scheduler] },
  moe: { from: [[29, 6, -176], [0, 2, -204]], to: [[-25, 18, -178], [0, 3, -204]] },
  cluster: { from: [[-18, 12, -236], CENTER.cluster], to: [[-65, 10, -238], CENTER.cluster] },
  screens: { from: [[0, 0.6, -336], [0, 0.6, -346]], to: [[0, 0.6, -336], [0, 0.6, -346]] },
  team: { from: [[0, 4, -350], CENTER.star], to: [[0, 2.5, -386], [0, 4, -446]] },
  // Looking above the star drops its core below the download panel, keeping the text readable.
  download: { from: [[0, 2, -392], [0, 6.5, -446]], to: [[0, 0.8, -404], [0, 7.5, -446]] },
};
const CENTERED_CHAPTERS = new Set(['download']);
// How far right of centre each chapter's scene sits on wide screens (share of the half width).
const FRAME_SHIFTS = { scheduler: 0.44, api: 0.34 };
// On narrow screens the hero GPU sits in the free space below the copy (share of the half height).
const NARROW_DROP = { hero: 0.72 };

// Pegasus from the hero SVG (720 × 560 viewBox) with visual magnitudes.
const PEG_STARS = {
  enif: [662.2, 436.2, 2.38], biham: [555.1, 504, 3.53], homam: [422.4, 429.4, 3.4],
  markab: [330.2, 359.5, 2.48], scheat: [334.5, 152.5, 2.42], algenib: [57.8, 348.2, 2.83],
  alpheratz: [100.5, 118.7, 2.06], matar: [407.8, 115.9, 2.94], pi: [522.4, 56, 4.29],
  mu: [384.6, 208.6, 3.51], lambda: [397.7, 225, 3.95], iota: [543.5, 186.5, 3.76], kappa: [629.8, 170.8, 4.13],
};
const PEG_LINES = [
  ['alpheratz', 'scheat'], ['scheat', 'markab'], ['markab', 'algenib'], ['algenib', 'alpheratz'],
  ['markab', 'homam'], ['homam', 'biham'], ['biham', 'enif'], ['scheat', 'matar'], ['matar', 'pi'],
  ['scheat', 'mu'], ['mu', 'lambda'], ['lambda', 'iota'], ['iota', 'kappa'],
];
const PEG_NAMED = ['enif', 'markab', 'scheat', 'algenib', 'alpheratz', 'homam', 'biham', 'matar'];
const PEG_SCALE = 0.085;
const PEG_POSITION = [22, 19, -112];

const SCREENS = [
  ['assets/shots/web.webp', 2160, 1256], ['assets/shots/settings.webp', 2160, 1335],
  ['assets/shots/cluster.webp', 2160, 1368], ['assets/shots/server.webp', 1380, 860],
  ['assets/shots/models.webp', 1380, 860], ['assets/shots/discover.webp', 1380, 860],
  ['assets/shots/presets.webp', 1380, 860], ['assets/shots/playground.webp', 1380, 860],
];
const SCREEN_RADIUS = 15;
const SCREEN_HEIGHT = 5.4;
const SCREEN_OPACITY = 0.96;
const SCREEN_FADE_EASE = 3;
const SCREEN_DIM_EASE = 10; // dimming is quicker, so a screenshot never flashes up under the copy
// A screenshot behind the chapter's copy or panel dims to a faint backdrop so the text stays readable.
// Blending is linear and the output is sRGB, so a small opacity still reads brighter than it sounds.
const SCREEN_BEHIND_FACTOR = 0.02;
// Share of a screenshot's visible part under a panel where dimming starts and where it is complete;
// the focused screenshot touching a panel edge stays bright.
const SCREEN_OVERLAP_START = 0.25;
const SCREEN_OVERLAP_FULL = 0.5;
const SCREEN_SAMPLES_X = 8;
const SCREEN_SAMPLES_Y = 5;

// Shaders ---------------------------------------------------------------------------------------
const POINT_VERTEX = /* glsl */ `
attribute vec3 aColor;
attribute float aSize;
attribute float aPhase;
uniform float uTime;
uniform float uScale;
uniform float uFade;
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  float twinkle = 0.72 + 0.28 * sin(uTime * (0.6 + aPhase * 1.8) + aPhase * 40.0);
  vAlpha = twinkle * uFade;
  vColor = aColor;
  gl_PointSize = max(1.0, aSize * uScale / -mv.z);
}`;

const DOT_FRAGMENT = /* glsl */ `
uniform float uLight;
varying vec3 vColor;
varying float vAlpha;
void main() {
  float d = length(gl_PointCoord - 0.5);
  float a = smoothstep(0.5, 0.0, d);
  a = a * a * vAlpha;
  if (a < 0.01) discard;
  gl_FragColor = vec4(mix(vColor, vColor * 0.45, uLight), a * mix(1.0, 0.75, uLight));
}`;

const FLARE_FRAGMENT = /* glsl */ `
uniform float uLight;
varying vec3 vColor;
varying float vAlpha;
void main() {
  vec2 uv = gl_PointCoord * 2.0 - 1.0;
  float r = length(uv);
  float core = exp(-r * 7.0);
  float glow = exp(-r * 2.6) * 0.32;
  float rays = exp(-abs(uv.y) * 36.0) * max(0.0, 1.0 - abs(uv.x)) + exp(-abs(uv.x) * 36.0) * max(0.0, 1.0 - abs(uv.y));
  float a = (core + glow + rays * 0.65) * vAlpha;
  if (a < 0.01) discard;
  gl_FragColor = vec4(mix(vColor, vColor * 0.45, uLight), min(a, 1.0));
}`;

const BEAM_VERTEX = /* glsl */ `
attribute vec3 aP1;
attribute vec3 aP2;
attribute vec4 aParams;
attribute vec3 aColor;
uniform float uTime;
uniform float uScale;
varying vec3 vColor;
varying float vAlpha;
void main() {
  float t = fract(aParams.x + uTime * aParams.y);
  vec3 p = mix(mix(position, aP1, t), mix(aP1, aP2, t), t);
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  vAlpha = smoothstep(0.0, 0.06, t) * (1.0 - smoothstep(0.86, 1.0, t)) * aParams.w;
  vColor = aColor;
  gl_PointSize = max(1.0, aParams.z * uScale / -mv.z);
}`;

const BILLBOARD_VERTEX = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const STAR_FRAGMENT = /* glsl */ `
uniform vec3 uColor;
uniform vec3 uCore;
uniform float uTime;
uniform float uLight;
uniform float uIntensity;
varying vec2 vUv;
void main() {
  vec2 uv = vUv * 2.0 - 1.0;
  float r = length(uv);
  float pulse = 1.0 + 0.06 * sin(uTime * 1.3);
  float core = exp(-r * 9.0 / pulse);
  float glow = exp(-r * 3.2) * 0.45;
  float rayH = exp(-abs(uv.y) * 70.0) * pow(max(0.0, 1.0 - abs(uv.x)), 1.6);
  float rayV = exp(-abs(uv.x) * 70.0) * pow(max(0.0, 1.0 - abs(uv.y)), 1.6);
  vec2 d = vec2(uv.x + uv.y, uv.x - uv.y) * 0.7071;
  float diag = (exp(-abs(d.y) * 90.0) * pow(max(0.0, 1.0 - abs(d.x) * 2.2), 2.0)
    + exp(-abs(d.x) * 90.0) * pow(max(0.0, 1.0 - abs(d.y) * 2.2), 2.0)) * 0.5;
  // Fade everything to zero before the quad's edge so its outline never shows.
  float edge = 1.0 - smoothstep(0.3, 0.98, r);
  float a = (glow * edge + rayH + rayV + diag) * uIntensity;
  vec3 color = mix(uColor, uCore, clamp(core * 1.4, 0.0, 1.0));
  float alpha = clamp(a + core, 0.0, 1.0) * mix(1.0, edge, step(0.98, r));
  if (alpha < 0.005) discard;
  gl_FragColor = vec4(mix(color, color * 0.6, uLight), alpha);
}`;

let stopped = false;

if (root.classList.contains('world')) {
  start().catch(fallBack);
}

// Back to the plain document: stop the render loop and undo everything the world changed.
function fallBack() {
  stopped = true;
  root.classList.remove('world', 'world-ready');
  root.style.removeProperty('--flash');
  document.querySelector('.world-canvas')?.remove();
  document.querySelector('.world-labels')?.remove();
  for (const chapter of document.querySelectorAll('[data-chapter]')) {
    for (const prop of ['--p', '--copy', '--hud']) chapter.style.removeProperty(prop);
    chapter.classList.remove('is-live', 'is-tall');
  }
}

// Small helpers -------------------------------------------------------------------------------------
function random(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const clamp01 = x => Math.min(1, Math.max(0, x));
const smoothstep = (a, b, x) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const easeInOut = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const lerp = (a, b, t) => a + (b - a) * t;

async function start() {
  const canvas = document.createElement('canvas');
  canvas.className = 'world-canvas';
  canvas.setAttribute('aria-hidden', 'true');
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, powerPreference: 'high-performance' });
  if (!gl) throw new Error('WebGL 2 is not available');
  const THREE = await import(VENDOR_URL);
  const r = random(1764);

  const renderer = new THREE.WebGLRenderer({ canvas, context: gl });
  renderer.toneMapping = THREE.NoToneMapping;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color();
  scene.fog = new THREE.FogExp2(0x000000, FOG_DENSITY);
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 3000);
  const composer = new THREE.EffectComposer(renderer);
  composer.addPass(new THREE.RenderPass(scene, camera));
  const bloom = new THREE.UnrealBloomPass(new THREE.Vector2(1, 1), BLOOM_STRENGTH, BLOOM_RADIUS, BLOOM_THRESHOLD);
  composer.addPass(bloom);
  composer.addPass(new THREE.OutputPass());

  const v3 = a => new THREE.Vector3(...a);
  let palette = PALETTE.dark;
  let light = false;

  // Materials remember their palette key so a theme change can recolour everything.
  const registry = [];
  const shaderMaterials = [];
  function themeMaterial(entry) {
    const { material } = entry;
    material.color.set(palette[entry.key]);
    material.userData.base = light ? entry.lightOpacity : entry.opacity;
    material.opacity = material.userData.base;
    material.blending = light || !entry.additive ? THREE.NormalBlending : THREE.AdditiveBlending;
    material.needsUpdate = true;
  }
  // Materials created later (scheduler blocks appear on demand) take the current theme right away.
  function remember(material, key, opacity, lightOpacity, additive = true) {
    const entry = { material, key, opacity, lightOpacity: lightOpacity ?? opacity, additive };
    registry.push(entry);
    themeMaterial(entry);
    return material;
  }
  // Fills use normal blending so stacked glass never burns out to white; only glow parts add light.
  const meshMat = (key, opacity, lightOpacity, glow = false) => remember(
    new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false }), key, opacity, lightOpacity, glow,
  );
  const glowMat = (key, opacity, lightOpacity) => meshMat(key, opacity, lightOpacity, true);
  const lineMat = (key, opacity, lightOpacity) => remember(
    new THREE.LineBasicMaterial({ transparent: true, depthWrite: false }), key, opacity, lightOpacity,
  );
  function shaderPoints(vertexShader, fragmentShader, extraUniforms = {}) {
    const material = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uScale: { value: 1 }, uLight: { value: 0 }, uFade: { value: 1 }, ...extraUniforms },
      vertexShader, fragmentShader, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    });
    shaderMaterials.push(material);
    return material;
  }
  function glassBox(parent, size, pos, edgeKey, edgeOpacity = 0.85, fillOpacity = 0.22, fillKey = 'glass') {
    const geometry = new THREE.BoxGeometry(...size);
    const fill = new THREE.Mesh(geometry, meshMat(fillKey, fillOpacity * 0.6, fillOpacity * 0.9));
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geometry), lineMat(edgeKey, edgeOpacity));
    fill.position.set(...pos);
    edges.position.set(...pos);
    parent.add(fill, edges);
    return { fill, edges };
  }
  function lines(parent, coords, key, opacity) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(coords, 3));
    const segments = new THREE.LineSegments(geometry, lineMat(key, opacity));
    parent.add(segments);
    return segments;
  }
  function circle(parent, radius, key, opacity, segments = 128) {
    const coords = [];
    for (let i = 0; i < segments; i += 1) {
      const a = (i / segments) * TAU;
      const b = ((i + 1) / segments) * TAU;
      coords.push(Math.cos(a) * radius, 0, Math.sin(a) * radius, Math.cos(b) * radius, 0, Math.sin(b) * radius);
    }
    return lines(parent, coords, key, opacity);
  }

  // Point clouds keep palette keys per point so they can be recoloured.
  const clouds = [];
  function pointCloud(parent, points, fragment = DOT_FRAGMENT) {
    const n = points.length;
    const geometry = new THREE.BufferGeometry();
    const pos = new Float32Array(n * 3);
    const size = new Float32Array(n);
    const phase = new Float32Array(n);
    points.forEach((p, i) => {
      pos.set(p.pos, i * 3);
      size[i] = p.size;
      phase[i] = p.phase ?? r();
    });
    geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geometry.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    geometry.setAttribute('aPhase', new THREE.BufferAttribute(phase, 1));
    geometry.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    const cloud = new THREE.Points(geometry, shaderPoints(POINT_VERTEX, fragment));
    cloud.frustumCulled = false;
    cloud.userData.keys = points.map(p => p.key);
    cloud.userData.gains = points.map(p => p.gain ?? 1);
    parent.add(cloud);
    clouds.push(cloud);
    return cloud;
  }

  // Beams: comets with short trails flying along quadratic Bézier curves.
  const beamSets = [];
  function beams(parent, defs) {
    const total = defs.reduce((sum, d) => sum + d.comets * TRAIL, 0);
    const geometry = new THREE.BufferGeometry();
    const p0 = new Float32Array(total * 3);
    const p1 = new Float32Array(total * 3);
    const p2 = new Float32Array(total * 3);
    const params = new Float32Array(total * 4);
    const keys = [];
    let i = 0;
    for (const d of defs) {
      for (let c = 0; c < d.comets; c += 1) {
        const phase = r();
        for (let t = 0; t < TRAIL; t += 1) {
          p0.set(d.p0, i * 3);
          p1.set(d.p1, i * 3);
          p2.set(d.p2, i * 3);
          const k = 1 - t / TRAIL;
          params.set([phase - t * TRAIL_STEP, d.speed * (0.85 + r() * 0.3), d.size * (0.35 + 0.65 * k), (d.alpha ?? 1) * k], i * 4);
          keys.push(d.key);
          i += 1;
        }
      }
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(p0, 3));
    geometry.setAttribute('aP1', new THREE.BufferAttribute(p1, 3));
    geometry.setAttribute('aP2', new THREE.BufferAttribute(p2, 3));
    geometry.setAttribute('aParams', new THREE.BufferAttribute(params, 4));
    geometry.setAttribute('aColor', new THREE.BufferAttribute(new Float32Array(total * 3), 3));
    const set = new THREE.Points(geometry, shaderPoints(BEAM_VERTEX, DOT_FRAGMENT));
    set.frustumCulled = false;
    set.userData.keys = keys;
    set.userData.gains = keys.map(() => 1);
    parent.add(set);
    beamSets.push(set);
    return set;
  }
  const curve = (from, to, lift = [0, 4, 0]) => {
    const mid = from.map((v, i) => (v + to[i]) / 2 + lift[i]);
    return { p0: from, p1: mid, p2: to };
  };

  // Labels: HTML text pinned to points in the world.
  const labelLayer = document.createElement('div');
  labelLayer.className = 'world-labels';
  labelLayer.setAttribute('aria-hidden', 'true');
  const labels = [];
  function label(chapter, pos, html, cls = '', priority = 0) {
    const el = document.createElement('div');
    el.className = `world-label ${cls}`;
    const parts = html.split('|');
    const title = document.createElement('b');
    title.textContent = parts[0];
    el.append(title);
    if (parts[1]) {
      const sub = document.createElement('span');
      sub.textContent = parts[1];
      el.append(sub);
    }
    labelLayer.append(el);
    // `size` is measured at the start of the next frame; `stale` asks for a new measurement while the
    // old size stays in use, so a restyled label never drops out for a frame.
    const entry = { chapter, pos: pos.clone ? pos.clone() : v3(pos), el, active: false, priority, size: null, stale: true };
    labels.push(entry);
    labels.sort(byPriority);
    return entry;
  }
  function byPriority(a, b) {
    return b.priority - a.priority; // Array#sort is stable, so equal priority keeps creation order
  }

  const groups = {};
  const addGroup = name => {
    groups[name] = new THREE.Group();
    scene.add(groups[name]);
    return groups[name];
  };

  // Sky -------------------------------------------------------------------------------------------
  const skyGroup = new THREE.Group();
  scene.add(skyGroup);
  const skyCenter = [0, 0, -220];
  const stars = [];
  for (let i = 0; i < 7000; i += 1) {
    const u = r() * 2 - 1;
    const th = r() * TAU;
    const rad = 650 + r() * 500;
    const s = Math.sqrt(1 - u * u);
    const roll = r();
    stars.push({
      pos: [skyCenter[0] + Math.cos(th) * s * rad, skyCenter[1] + u * rad * 0.7, skyCenter[2] + Math.sin(th) * s * rad],
      size: 3 + r() * r() * 9, key: roll > 0.94 ? 'gold' : roll > 0.85 ? 'chat' : 'star', gain: 0.45 + r() * 0.55,
    });
  }
  pointCloud(skyGroup, stars);
  const nebula = [];
  for (let i = 0; i < 46; i += 1) {
    const th = r() * TAU;
    const u = r() * 1.2 - 0.6;
    nebula.push({
      pos: [Math.cos(th) * 520, u * 260, skyCenter[2] + Math.sin(th) * 520],
      size: 900 + r() * 1400, key: ['chat', 'embed', 'chat', 'rerank'][i % 4], gain: 0.012 + r() * 0.014,
    });
  }
  const nebulaCloud = pointCloud(skyGroup, nebula);

  // Pegasus with Enif behind the hero.
  const pegasus = new THREE.Group();
  pegasus.position.set(...PEG_POSITION);
  skyGroup.add(pegasus);
  const pegLocal = key => [(PEG_STARS[key][0] - 360) * PEG_SCALE, -(PEG_STARS[key][1] - 280) * PEG_SCALE, 0];
  const pegCoords = [];
  for (const [a, b] of PEG_LINES) pegCoords.push(...pegLocal(a), ...pegLocal(b));
  lines(pegasus, pegCoords, 'edge', 0.55, 0.5);
  pointCloud(pegasus, Object.keys(PEG_STARS).map(key => ({
    pos: pegLocal(key), size: key === 'enif' ? 26 : 12 - (PEG_STARS[key][2] - 2) * 2.6, key: key === 'enif' ? 'gold' : 'white', gain: 1,
  })), FLARE_FRAGMENT);
  for (const key of PEG_NAMED) {
    const world = v3(pegLocal(key)).add(pegasus.position);
    label('hero', world, key === 'enif' ? 'Enif|ε Peg · 21h 44m · +09° 53′' : key[0].toUpperCase() + key.slice(1), key === 'enif' ? 'is-enif' : 'is-star');
  }

  // Hero: holographic GPU --------------------------------------------------------------------------
  const hero = addGroup('hero');
  const gpu = new THREE.Group();
  hero.add(gpu);
  const W = 12;
  const D = 5.2;
  glassBox(gpu, [W, 0.18, D], [0, 0, 0], 'edge', 0.9, 0.45);
  glassBox(gpu, [W - 0.6, 1.25, D - 0.7], [0, 0.82, 0], 'chat', 0.8, 0.08);
  const fins = [];
  for (let x = -W / 2 + 0.6; x <= W / 2 - 0.6; x += 0.22) {
    const z = (D - 0.9) / 2;
    fins.push(x, 0.26, -z, x, 1.38, -z, x, 0.26, z, x, 1.38, z);
  }
  lines(gpu, fins, 'edge', 0.22);
  const fans = [];
  [-3.75, 0, 3.75].forEach((x, i) => {
    const fan = new THREE.Group();
    fan.position.set(x, 1.5, 0);
    const ring = new THREE.Mesh(new THREE.TorusGeometry(1.5, 0.035, 8, 72), glowMat('chat', 0.9));
    ring.rotation.x = Math.PI / 2;
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.36, 0.06, 24), glowMat('gold', 0.8));
    const rotor = new THREE.Group();
    for (let b = 0; b < 9; b += 1) {
      const holder = new THREE.Group();
      holder.rotation.y = (b / 9) * TAU;
      const blade = new THREE.Mesh(new THREE.BoxGeometry(1.02, 0.025, 0.3), glowMat('chat', 0.32));
      blade.position.set(0.85, 0, 0);
      blade.rotation.x = 0.35;
      holder.add(blade);
      rotor.add(holder);
    }
    fan.add(ring, hub, rotor);
    gpu.add(fan);
    fans.push({ rotor, speed: (i % 2 ? -1 : 1) * (2.2 + i * 0.35) });
  });
  const die = new THREE.Mesh(new THREE.BoxGeometry(1.7, 0.14, 1.7), glowMat('gold', 0.7));
  die.position.set(0, 0.17, 0);
  gpu.add(die);
  const chipKinds = ['chat', 'speech', 'embed', 'image', 'chat', 'rerank', 'image', 'speech'];
  const chips = [[-2.2, -1.55], [-2.2, -0.52], [-2.2, 0.52], [-2.2, 1.55], [2.2, -1.55], [2.2, -0.52], [2.2, 0.52], [2.2, 1.55]].map(([x, z], i) => {
    const chip = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.1, 0.62), glowMat(chipKinds[i], 0.75));
    chip.position.set(x, 0.15, z);
    gpu.add(chip);
    return chip;
  });
  const fingers = [];
  for (let x = -4.6; x <= -0.4; x += 0.16) fingers.push(x, 0, D / 2, x, 0, D / 2 + 0.42);
  lines(gpu, fingers, 'gold', 0.9);
  glassBox(gpu, [0.12, 1.9, D + 0.2], [-W / 2 - 0.06, 0.55, 0], 'edge', 0.8, 0.18);
  glassBox(gpu, [1.1, 0.45, 0.6], [W / 2 - 1.4, 1.62, -D / 2 + 0.6], 'gold', 0.9, 0.25);
  pointCloud(gpu, [{ pos: [0, 0.3, 0], size: 1.1, key: 'gold' }], FLARE_FRAGMENT);
  gpu.rotation.set(0.52, -0.62, 0.14);
  gpu.updateMatrixWorld(true);
  const slot = gpu.localToWorld(new THREE.Vector3(-2.5, 0, D / 2 + 0.5)).toArray();
  // Requests arrive from deep space behind and below the card, away from the headline.
  const heroStreams = [];
  for (let i = 0; i < 14; i += 1) {
    const a = (i / 14) * TAU;
    const from = [slot[0] + 10 + Math.cos(a) * 16, slot[1] - 16 + Math.sin(a) * 9, slot[2] - 30 + Math.sin(a * 2) * 10];
    heroStreams.push({ ...curve(from, slot, [r() * 6 - 3, 5, 6]), key: KINDS[i % KINDS.length], comets: 3, speed: 0.2, size: 0.34 });
  }
  beams(hero, heroStreams);

  // One API: five model worlds around one endpoint -------------------------------------------------
  const api = addGroup('api');
  api.position.set(...CENTER.api);
  const core = new THREE.Group();
  api.add(core);
  core.add(new THREE.Mesh(new THREE.SphereGeometry(1.1, 32, 16), glowMat('white', 0.75)));
  const coreIco = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(2.2, 1)), lineMat('gold', 0.8));
  const coreOcta = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.OctahedronGeometry(3.1, 0)), lineMat('chat', 0.45));
  core.add(coreIco, coreOcta);
  pointCloud(core, [{ pos: [0, 0, 0], size: 4.5, key: 'gold' }], FLARE_FRAGMENT);
  label('api', v3(CENTER.api).add(v3([0, 4, 0])), '/v1|one endpoint', 'is-core');
  const planets = [];
  const tilt = 0.32;
  KINDS.forEach((kind, i) => {
    const radius = 5.2 + i * 1.0;
    const angle = (i / KINDS.length) * TAU + 0.6;
    const orbit = circle(api, radius, kind, 0.16, 160);
    orbit.rotation.x = tilt;
    const local = new THREE.Vector3(Math.cos(angle) * radius, 0, Math.sin(angle) * radius).applyAxisAngle(new THREE.Vector3(1, 0, 0), tilt);
    const planet = new THREE.Group();
    planet.position.copy(local);
    const size = 0.85 + (i % 3) * 0.15;
    const shell = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(size, 1)), lineMat(kind, 0.9));
    const body = new THREE.Mesh(new THREE.SphereGeometry(size * 0.72, 24, 12), meshMat(kind, 0.4));
    planet.add(shell, body);
    if (i % 2 === 0) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(size * 1.6, 0.018, 6, 80), glowMat(kind, 0.6));
      ring.rotation.x = Math.PI / 2 + 0.4;
      planet.add(ring);
    }
    pointCloud(planet, [{ pos: [0, 0, 0], size: 1.3, key: kind }], FLARE_FRAGMENT);
    api.add(planet);
    const world = local.clone().add(v3(CENTER.api));
    const entry = label('api', world.clone().add(v3([0, size + 1.2, 0])), `${KIND_LABELS[kind][0]}|${KIND_LABELS[kind][1]}`, `is-planet k-${kind}`);
    planets.push({ group: planet, shell, kind, label: entry, scale: 1 });
  });
  const apiStreams = [];
  for (let i = 0; i < 16; i += 1) {
    const u = r() * 2 - 1;
    const th = r() * TAU;
    const s = Math.sqrt(1 - u * u);
    const from = [Math.cos(th) * s * 30, u * 18, Math.sin(th) * s * 30];
    apiStreams.push({ ...curve(from, [0, 0, 0], [r() * 8 - 4, r() * 8 - 4, r() * 8 - 4]), key: i % 3 ? 'white' : 'gold', comets: 2, speed: 0.2, size: 0.26 });
  }
  for (const p of planets) {
    const to = p.group.position.toArray();
    apiStreams.push({ ...curve([0, 0, 0], to, [0, 2, 0]), key: p.kind, comets: 3, speed: 0.32, size: 0.3 });
  }
  beams(api, apiStreams);

  // Scheduler: GPU memory lanes driven by the simulation ---------------------------------------------
  const sched = addGroup('scheduler');
  sched.position.set(...CENTER.scheduler);
  sched.scale.setScalar(SCHED_SCALE);
  const schedWorld = local => v3(local).multiplyScalar(SCHED_SCALE).add(sched.position);
  const LANE_X0 = -12;
  const LANES = [{ z: -2.6, gib: 24, name: 'GPU 0|24 GiB' }, { z: 2.6, gib: 16, name: 'GPU 1|16 GiB' }];
  for (const lane of LANES) {
    glassBox(sched, [lane.gib + 0.6, 0.12, 3.6], [LANE_X0 + lane.gib / 2, -0.06, lane.z], 'edge', 0.85, 0.35);
    const ticks = [];
    for (let g = 0; g <= lane.gib; g += 1) {
      const h = g % 4 === 0 ? 0.5 : 0.22;
      ticks.push(LANE_X0 + g, 0, lane.z + 1.85, LANE_X0 + g, 0, lane.z + 1.85 + h);
    }
    lines(sched, ticks, 'edge', 0.5);
    const budget = LANE_X0 + lane.gib * 0.95;
    lines(sched, [budget, 0, lane.z - 1.8, budget, 3.2, lane.z - 1.8, budget, 0, lane.z + 1.8, budget, 3.2, lane.z + 1.8, budget, 3.2, lane.z - 1.8, budget, 3.2, lane.z + 1.8], 'gold', 0.8);
    label('scheduler', schedWorld([LANE_X0 - 1.6, 0.4, lane.z]), lane.name, 'is-lane');
  }
  label('scheduler', schedWorld([LANE_X0 + 24 * 0.95, 3.8, -2.6]), '95%|budget', 'is-budget');
  const blockUnit = new THREE.BoxGeometry(1, 1, 1);
  const blockEdges = new THREE.EdgesGeometry(blockUnit);
  const blocks = new Map();
  function blockFor(model) {
    let block = blocks.get(model.key);
    if (!block) {
      const group = new THREE.Group();
      const fill = new THREE.Mesh(blockUnit, meshMat(model.kind, 0.34, 0.45));
      const edges = new THREE.LineSegments(blockEdges, lineMat(model.kind, 1));
      group.add(fill, edges);
      const pin = model.pinned ? lines(group, [0, 0.5, 0, 0, 2.2, 0], 'gold', 0.95) : null;
      sched.add(group);
      const tag = label('scheduler', new THREE.Vector3(), model.label, `is-block k-${model.kind}`, BLOCK_LABEL_PRIORITY);
      block = { group, fill, edges, pin, tag, x: 0, w: 0.01, h: 0.01, opacity: 0 };
      blocks.set(model.key, block);
    }
    return block;
  }
  const busyDots = pointCloud(sched, Array.from({ length: 40 }, () => ({ pos: [0, -100, 0], size: 0.55, key: 'white' })), FLARE_FRAGMENT);
  const queueDots = pointCloud(sched, Array.from({ length: 12 }, () => ({ pos: [0, -100, 0], size: 0.75, key: 'gold' })), FLARE_FRAGMENT);
  label('scheduler', schedWorld([LANE_X0 - 3.2, 2.6, 0]), 'Queue|oldest first', 'is-queue');

  // MoE tower ------------------------------------------------------------------------------------------
  const moe = addGroup('moe');
  moe.position.set(...CENTER.moe);
  const LAYERS = 48;
  const RAM_LAYERS = 36;
  const ATTN = 12;
  const EXPERTS = 18;
  const GAP = 0.44;
  const towerHalf = ((LAYERS - 1) * GAP) / 2;
  // Opaque cubes tinted per instance; the material stays white so instance colours show as they are.
  const cubes = new THREE.InstancedMesh(new THREE.BoxGeometry(0.24, 0.24, 0.24), new THREE.MeshBasicMaterial({ color: 0xffffff }), LAYERS * (ATTN + EXPERTS));
  cubes.frustumCulled = false;
  moe.add(cubes);
  const tower = [];
  for (let layer = 0; layer < LAYERS; layer += 1) {
    const y = -towerHalf + layer * GAP;
    for (let j = 0; j < ATTN; j += 1) tower.push({ layer, y, angle: (j / ATTN) * TAU + layer * 0.3, attn: true });
    for (let j = 0; j < EXPERTS; j += 1) {
      tower.push({ layer, y, angle: (j / EXPERTS) * TAU + layer * 0.21, attn: false, spread: r(), lift: r() * 2 - 1 });
    }
  }
  const vram = new THREE.Group();
  moe.add(vram);
  const vramLines = [];
  for (let k = 0; k < 16; k += 1) {
    const a = (k / 16) * TAU;
    vramLines.push(Math.cos(a) * 3.7, -towerHalf - 0.6, Math.sin(a) * 3.7, Math.cos(a) * 3.7, towerHalf + 0.6, Math.sin(a) * 3.7);
  }
  const vramMat = lineMat('red', 0.55);
  const vramWalls = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(vramLines, 3)), vramMat);
  vram.add(vramWalls);
  const capTop = circle(vram, 3.7, 'red', 0.8, 64);
  capTop.position.y = towerHalf + 0.6;
  const capBottom = circle(vram, 3.7, 'red', 0.8, 64);
  capBottom.position.y = -towerHalf - 0.6;
  const ramOrbit = new THREE.Mesh(new THREE.TorusGeometry(10.2, 0.03, 6, 160), glowMat('gold', 0.55));
  ramOrbit.rotation.x = Math.PI / 2;
  ramOrbit.position.y = -3;
  moe.add(ramOrbit);
  const moeVram = label('moe', v3(CENTER.moe).add(v3([0, towerHalf + 2.2, 0])), 'GPU|16 GiB', 'is-vram');
  label('moe', v3(CENTER.moe).add(v3([11.5, -3, 0])), 'System RAM|experts of 36 layers', 'is-ram');
  const dummy = new THREE.Object3D();
  const cubeColor = new THREE.Color();

  // Cluster --------------------------------------------------------------------------------------------
  const cluster = addGroup('cluster');
  cluster.position.set(...CENTER.cluster);
  function rack(pos, size, key, name) {
    const g = new THREE.Group();
    g.position.set(...pos);
    glassBox(g, size, [0, 0, 0], key, 0.9, 0.2);
    const slots = [];
    const [w, h, d] = size;
    for (let k = 1; k < 8; k += 1) {
      const y = -h / 2 + (k / 8) * h;
      slots.push(-w / 2 + 0.2, y, d / 2 + 0.01, w / 2 - 0.2, y, d / 2 + 0.01);
    }
    lines(g, slots, key, 0.45);
    pointCloud(g, Array.from({ length: 7 }, (_, k) => ({ pos: [w / 2 - 0.35, -h / 2 + ((k + 0.5) / 8) * h, d / 2 + 0.05], size: 0.3, key })), FLARE_FRAGMENT);
    cluster.add(g);
    label('cluster', v3(CENTER.cluster).add(v3(pos)).add(v3([0, h / 2 + 1.1, 0])), name, 'is-node');
    return g;
  }
  const masterPos = [0, 0, 0];
  const workerDefs = [[[-9, 1.5, -7], 'chat', 'gpu-west|qwen3-coder'], [[9, 1, -6], 'embed', 'gpu-east|nomic-embed'], [[2, -2.5, -14], 'speech', 'workstation|whisper']];
  rack(masterPos, [3.6, 6, 2.6], 'white', 'master|one /v1 address');
  for (const [pos, key, name] of workerDefs) rack(pos, [2.6, 4.6, 2], key, name);
  const apps = [];
  for (let k = 0; k < 14; k += 1) apps.push({ pos: [-6 + r() * 12, 9 + r() * 3, 6 + r() * 4], size: 0.55, key: 'white' });
  pointCloud(cluster, apps, FLARE_FRAGMENT);
  label('cluster', v3(CENTER.cluster).add(v3([0, 13.2, 8])), 'Apps|SDKs · agents · chat UIs', 'is-apps');
  const clusterStreams = apps.map(a => ({ ...curve(a.pos, [0, 3, 0], [0, 1, 0]), key: 'white', comets: 1, speed: 0.28, size: 0.26 }));
  for (const [pos, key] of workerDefs) clusterStreams.push({ ...curve([0, 0, 0], pos, [0, 3.5, 0]), key, comets: 4, speed: 0.3, size: 0.32 });
  beams(cluster, clusterStreams);
  const copyCurve = new THREE.QuadraticBezierCurve3(v3([1.8, -1.5, 0]), v3([9, -6, -6]), v3(workerDefs[2][0]));
  const copyLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints(copyCurve.getPoints(60)), remember(new THREE.LineDashedMaterial({ transparent: true, depthWrite: false, dashSize: 0.5, gapSize: 0.35 }), 'gold', 0.9));
  copyLine.computeLineDistances();
  cluster.add(copyLine);
  const copyCube = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.55, 0.55), glowMat('gold', 0.9));
  cluster.add(copyCube);
  label('cluster', v3(CENTER.cluster).add(v3([10, -6.5, -6])), 'model copy|SHA-256 verified', 'is-copy');

  // Screens ring ---------------------------------------------------------------------------------------
  const screens = addGroup('screens');
  screens.position.set(...CENTER.screens);
  const screenPlanes = SCREENS.map(([url, w, h], i) => {
    const aspect = w / h;
    const geometry = new THREE.PlaneGeometry(SCREEN_HEIGHT * aspect, SCREEN_HEIGHT);
    const material = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide });
    const plane = new THREE.Mesh(geometry, material);
    const angle = (i / SCREENS.length) * TAU;
    plane.position.set(Math.sin(angle) * SCREEN_RADIUS, 0, -Math.cos(angle) * SCREEN_RADIUS);
    plane.rotation.y = -angle; // face the centre of the ring, where the camera stands
    const frame = new THREE.LineSegments(new THREE.EdgesGeometry(geometry), lineMat('chat', 0.8));
    frame.position.copy(plane.position);
    frame.quaternion.copy(plane.quaternion);
    frame.scale.setScalar(1.015);
    screens.add(plane, frame);
    return { plane, frame, material, url, loaded: false, shown: 0, fade: 1 };
  });
  let screensRequested = false;
  function loadScreens() {
    if (screensRequested) return;
    screensRequested = true;
    const loader = new THREE.TextureLoader();
    for (const s of screenPlanes) {
      loader.load(s.url, texture => {
        texture.colorSpace = THREE.SRGBColorSpace;
        s.material.map = texture;
        s.material.needsUpdate = true;
        s.loaded = true;
      });
    }
  }

  // The Enif star ---------------------------------------------------------------------------------------
  const finale = addGroup('star');
  finale.position.set(...CENTER.star);
  const starUniforms = {
    uColor: { value: new THREE.Color() }, uCore: { value: new THREE.Color() }, uTime: { value: 0 },
    uLight: { value: 0 }, uIntensity: { value: 1 },
  };
  const starMaterial = new THREE.ShaderMaterial({
    uniforms: starUniforms, vertexShader: BILLBOARD_VERTEX, fragmentShader: STAR_FRAGMENT,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  shaderMaterials.push(starMaterial);
  const billboard = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), starMaterial);
  billboard.scale.setScalar(78);
  finale.add(billboard);
  const halo = [];
  for (let i = 0; i < 1600; i += 1) {
    const u = r() * 2 - 1;
    const th = r() * TAU;
    const s = Math.sqrt(1 - u * u);
    const rad = 2 + Math.pow(r(), 2.2) * 34;
    halo.push({ pos: [Math.cos(th) * s * rad, u * rad * 0.6, Math.sin(th) * s * rad * 0.4], size: 0.5 + r() * 0.9, key: r() > 0.25 ? 'gold' : 'white', gain: 0.4 + r() * 0.6 });
  }
  pointCloud(finale, halo);
  const neighbours = [[11, 13.5, -4], [21, 5.5, -6]];
  pointCloud(finale, neighbours.map(pos => ({ pos, size: 3.2, key: 'white' })), FLARE_FRAGMENT);
  lines(finale, [2.5, 3, -1, ...neighbours[0], ...neighbours[0], ...neighbours[1]], 'edge', 0.6);

  // Chapters ---------------------------------------------------------------------------------------------
  const chapterEls = [...document.querySelectorAll('[data-chapter]')];
  const chapterNames = chapterEls.map(el => el.dataset.chapter);
  const chapterIndex = name => chapterNames.indexOf(name);
  const groupChapter = { hero: 'hero', api: 'api', scheduler: 'scheduler', moe: 'moe', cluster: 'cluster', screens: 'screens', star: 'download' };
  let tops = [];
  let heights = [];
  let vw = 0;
  let vh = 0;
  let wide = true;
  let ratio = 0;

  function measure() {
    const width = canvas.clientWidth || innerWidth;
    const height = canvas.clientHeight || innerHeight;
    const nextRatio = Math.min(devicePixelRatio || 1, MAX_PIXEL_RATIO);
    if (width !== vw || height !== vh || nextRatio !== ratio) {
      vw = width;
      vh = height;
      ratio = nextRatio;
      renderer.setPixelRatio(ratio);
      renderer.setSize(vw, vh, false);
      composer.setPixelRatio(ratio);
      composer.setSize(vw, vh);
      camera.aspect = vw / vh;
      camera.updateProjectionMatrix();
      wide = camera.aspect > WIDE_ASPECT;
      for (const m of shaderMaterials) if (m.uniforms.uScale) m.uniforms.uScale.value = vh * POINT_SCALE * ratio;
      // Breakpoints can restyle labels; measure them again on the next frame.
      for (const entry of labels) entry.stale = true;
    }
    // A chapter whose content cannot fit one screen stops pinning and flows normally, so nothing is
    // clipped. The content height does not depend on pinning, so this cannot oscillate.
    const headerH = parseFloat(getComputedStyle(root).getPropertyValue('--header-h')) || 0;
    for (const el of chapterEls) {
      const content = el.querySelector('.stage > .wrap');
      el.classList.toggle('is-tall', Boolean(content) && content.offsetHeight + headerH + TALL_MARGIN_PX > vh);
    }
    tops = chapterEls.map(el => el.getBoundingClientRect().top + scrollY);
    heights = chapterEls.map(el => el.offsetHeight);
  }

  // Raw progress of every chapter straight from the scroll position (0 before, 1 after). It spans the
  // whole chapter so the camera never stalls; the last chapter completes at the bottom of the page.
  const maxScroll = () => Math.max(1, document.documentElement.scrollHeight - vh);
  const span = i => (i === chapterEls.length - 1 ? Math.max(1, maxScroll() - tops[i]) : heights[i]);
  const raw = () => chapterEls.map((el, i) => clamp01((scrollY - tops[i]) / span(i)));
  // Scroll position where a chapter's overlay is fully shown (the hero starts at the very top).
  const dwellTop = i => {
    if (i <= 0) return 0;
    if (chapterEls[i].classList.contains('is-tall')) return tops[i];
    return Math.round(tops[i] + span(i) * (i === chapterEls.length - 1 ? LAST_ANCHOR_P : ANCHOR_P));
  };
  function timeline(progress) {
    for (let i = progress.length - 1; i >= 0; i -= 1) if (scrollY >= tops[i] - 1) return i + progress[i];
    return 0;
  }

  // Theme ------------------------------------------------------------------------------------------------
  const tmpColor = new THREE.Color();
  function recolor(cloud) {
    const colors = cloud.geometry.getAttribute('aColor');
    const { keys, gains } = cloud.userData;
    for (let i = 0; i < keys.length; i += 1) {
      tmpColor.set(palette[keys[i]]).multiplyScalar(gains[i]);
      colors.setXYZ(i, tmpColor.r, tmpColor.g, tmpColor.b);
    }
    colors.needsUpdate = true;
  }
  function applyTheme() {
    light = root.dataset.theme === 'light';
    palette = light ? PALETTE.light : PALETTE.dark;
    scene.background.set(palette.bg);
    scene.fog.color.set(palette.bg);
    bloom.enabled = !light;
    nebulaCloud.visible = !light; // soft glow clouds turn into grey smudges on a light background
    for (const entry of registry) themeMaterial(entry);
    for (const m of shaderMaterials) {
      m.uniforms.uLight.value = light ? 1 : 0;
      m.blending = light ? THREE.NormalBlending : THREE.AdditiveBlending;
      m.needsUpdate = true;
    }
    for (const cloud of [...clouds, ...beamSets]) recolor(cloud);
    starUniforms.uColor.value.set(palette.gold);
    starUniforms.uCore.value.set(light ? palette.gold : '#fffaf0');
    paintTower(lastPeel, true);
  }

  // Tower layout for a given peel-off amount (0: all experts on the GPU, 1: 36 layers in RAM).
  let lastPeel = -1;
  function paintTower(peel, force = false) {
    if (!force && Math.abs(peel - lastPeel) < 0.002) return;
    lastPeel = peel;
    tower.forEach((c, i) => {
      let rad = c.attn ? 1.3 : 2.55;
      let y = c.y;
      let key = c.attn ? 'chat' : 'edge';
      let mix = 0;
      if (!c.attn && c.layer < RAM_LAYERS) {
        const stagger = (c.layer / RAM_LAYERS) * 0.45;
        mix = easeInOut(clamp01((peel - stagger) / 0.55));
        rad = lerp(2.55, 8.6 + c.spread * 2.8, mix);
        y = lerp(c.y, -3 + c.lift * 5.5, mix);
        key = mix > 0.5 ? 'gold' : 'edge';
      }
      dummy.position.set(Math.cos(c.angle) * rad, y, Math.sin(c.angle) * rad);
      dummy.updateMatrix();
      cubes.setMatrixAt(i, dummy.matrix);
      cubeColor.set(palette[key]);
      if (!c.attn && c.layer >= RAM_LAYERS) cubeColor.set(palette.chat).lerp(tmpColor.set(palette.white), 0.35);
      if (!light) cubeColor.multiplyScalar(0.62); // dense cubes would bloom into a white wall
      cubes.setColorAt(i, cubeColor);
    });
    cubes.instanceMatrix.needsUpdate = true;
    if (cubes.instanceColor) cubes.instanceColor.needsUpdate = true;
    const fit = smoothstep(0.55, 0.85, peel);
    const wall = tmpColor.set(palette.red).lerp(new THREE.Color(palette.chat), fit);
    vramMat.color.copy(wall);
    capTop.material.color.copy(wall);
    capBottom.material.color.copy(wall);
    const fits = fit > 0.5;
    if (moeVram.el.classList.contains('is-fit') !== fits) {
      moeVram.el.classList.toggle('is-fit', fits);
      moeVram.stale = true; // " · fits" is shorter than " · does not fit"
    }
    document.getElementById('moe')?.classList.toggle('is-fit', fits);
  }

  // Scheduler lanes from the simulation snapshot ----------------------------------------------------
  const tmpVec = new THREE.Vector3();
  function updateLanes(dt, time) {
    const snapshot = window.enifSim?.snapshot();
    if (!snapshot) return;
    const byGpu = [[], []];
    for (const model of snapshot.models) {
      const block = blockFor(model);
      if (model.gpu === null) {
        block.targetH = 0;
        block.targetOpacity = 0;
        continue;
      }
      byGpu[model.gpu].push(model);
    }
    let busyIndex = 0;
    byGpu.forEach((models, gpuIndex) => {
      models.sort((a, b) => a.order - b.order);
      let x = LANE_X0;
      for (const model of models) {
        const block = blockFor(model);
        const width = Math.max(model.size, 0.9);
        block.targetX = x + width / 2;
        block.targetW = width - 0.12;
        block.z = LANES[gpuIndex].z;
        x += width;
        const progress = model.status === 'loading' ? model.progress : 1;
        block.targetH = model.status === 'unloading' ? 0 : 0.3 + 1.5 * progress;
        block.targetOpacity = 1;
        block.model = model;
        const blink = model.status === 'draining' ? 0.55 + 0.45 * Math.sin(time * 9) : model.status === 'loading' ? 0.75 + 0.25 * Math.sin(time * 14) : 1;
        block.blink = blink;
        for (let k = 0; k < Math.min(model.active, 6) && busyIndex < 40; k += 1) {
          const a = time * 2.4 + (k / Math.min(model.active, 6)) * TAU;
          busyDots.geometry.getAttribute('position').setXYZ(busyIndex, block.x + Math.cos(a) * (block.w / 2 + 0.3), block.h + 0.5 + Math.sin(time * 3 + k) * 0.15, block.z + Math.sin(a) * 1.4);
          busyDots.userData.keys[busyIndex] = model.kind;
          busyIndex += 1;
        }
      }
    });
    const busyPos = busyDots.geometry.getAttribute('position');
    for (let k = busyIndex; k < 40; k += 1) busyPos.setXYZ(k, 0, -100, 0);
    busyPos.needsUpdate = true;
    if (busyIndex) recolor(busyDots);
    const queuePos = queueDots.geometry.getAttribute('position');
    snapshot.queue.slice(0, 12).forEach((model, k) => {
      queuePos.setXYZ(k, LANE_X0 - 3.2, 0.4 + (k % 4) * 0.55, -1.5 + Math.floor(k / 4) * 1.5);
      queueDots.userData.keys[k] = model.kind;
    });
    for (let k = Math.min(12, snapshot.queue.length); k < 12; k += 1) queuePos.setXYZ(k, 0, -100, 0);
    queuePos.needsUpdate = true;
    recolor(queueDots);
    const ease = 1 - Math.exp(-dt * 7);
    for (const block of blocks.values()) {
      block.x = lerp(block.x || block.targetX || 0, block.targetX ?? block.x, ease);
      block.w = lerp(block.w, block.targetW ?? block.w, ease);
      block.h = lerp(block.h, block.targetH ?? 0, ease);
      block.opacity = lerp(block.opacity, block.targetOpacity ?? 0, ease);
      const visible = block.opacity > 0.02 && block.h > 0.03;
      block.group.visible = visible;
      block.tag.hidden = !visible;
      if (!visible) continue;
      block.group.position.set(block.x, block.h / 2, block.z);
      block.fill.scale.set(block.w, block.h, 3);
      block.edges.scale.set(block.w, block.h, 3);
      if (block.pin) block.pin.position.y = block.h / 2 - 0.5;
      const fade = block.opacity * (block.blink ?? 1);
      block.fill.material.opacity = block.fill.material.userData.base * fade;
      block.edges.material.opacity = block.edges.material.userData.base * fade;
      block.tag.pos.copy(tmpVec.set(block.x, block.h + (block.pin ? 2.6 : 0.7), block.z).multiplyScalar(SCHED_SCALE).add(sched.position));
      const status = block.model ? block.model.status : '';
      if (block.tag.el.dataset.status !== status) {
        block.tag.el.dataset.status = status; // adds or removes the " · loading" suffix
        block.tag.stale = true;
      }
    }
  }

  // Labels -------------------------------------------------------------------------------------------
  const projected = new THREE.Vector3();
  const panelEls = chapterEls.map(el => ({
    copy: [...el.querySelectorAll('.stage > .wrap > .copy')],
    hud: [...el.querySelectorAll('.stage > .wrap > .hud')],
  }));
  const rail = document.querySelector('[data-rail]');
  const panelRects = [];
  const placed = []; // left, top, right, bottom of every label already shown this frame
  function coversPanel(left, top, right, bottom, extra) {
    const m = LABEL_PANEL_MARGIN_PX + extra;
    return panelRects.some(r => left < r.right + m && right > r.left - m && top < r.bottom + m && bottom > r.top - m);
  }
  function hitsPlaced(left, top, right, bottom, extra) {
    const m = LABEL_GAP_PX + extra;
    for (let k = 0; k < placed.length; k += 4) {
      if (left < placed[k + 2] + m && right > placed[k] - m && top < placed[k + 3] + m && bottom > placed[k + 1] - m) return true;
    }
    return false;
  }
  // Every layout read of a frame, done before anything is written, so it never forces a reflow.
  // Panels count while visible; their boxes still carry last frame's slide-in offset, which is invisible.
  function addPanelRects(panels) {
    for (const panel of panels) {
      const rect = panel.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) panelRects.push(rect);
    }
  }
  function readLayout(show, showHud) {
    panelRects.length = 0;
    chapterNames.forEach((name, i) => {
      if ((show[name] ?? 0) >= MIN_LABEL_OPACITY) addPanelRects(panelEls[i].copy);
      if ((showHud[name] ?? 0) >= MIN_LABEL_OPACITY) addPanelRects(panelEls[i].hud);
    });
    // The chapter rail's current entry is a glass pill at the right edge (hidden on narrow screens).
    const railRect = rail?.querySelector('a[aria-current]')?.getBoundingClientRect();
    if (railRect && railRect.width > 0 && railRect.height > 0) panelRects.push(railRect);
    for (const entry of labels) {
      if (entry.stale) {
        entry.size = { w: entry.el.offsetWidth, h: entry.el.offsetHeight };
        entry.stale = false;
      }
    }
  }
  function updateLabels(show, dt) {
    placed.length = 0;
    const coverStep = 1 - Math.exp(-dt * LABEL_COVER_EASE);
    const hideStep = 1 - Math.exp(-dt * LABEL_HIDE_EASE);
    for (const entry of labels) {
      const opacity = show[entry.chapter] ?? 0;
      if (opacity < MIN_LABEL_OPACITY || entry.hidden) {
        if (entry.visible !== false) {
          entry.el.style.opacity = '0';
          entry.visible = false;
        }
        entry.cover = undefined;
        continue;
      }
      projected.copy(entry.pos).project(camera);
      // Behind the camera, or not measured yet: new this frame, or just restyled while it was hidden
      // (a block reappearing as " · loading"). Either way it shows from the next frame.
      const unmeasured = !entry.size || (entry.stale && entry.cover === undefined);
      if (projected.z > 1 || projected.z < -1 || unmeasured) {
        entry.el.style.opacity = '0';
        entry.visible = false;
        continue;
      }
      const x = (projected.x + 1) / 2 * vw;
      const y = (1 - projected.y) / 2 * vh;
      const { w, h } = entry.size;
      const left = x - w / 2;
      const top = y - h;
      const right = x + w / 2;
      // A hidden label needs a little more room to come back, so it does not flicker at the edge.
      const extra = entry.cover > 0.5 ? LABEL_HYSTERESIS_PX : 0;
      const covered = coversPanel(left, top, right, y, extra) || hitsPlaced(left, top, right, y, extra) ? 1 : 0;
      if (!covered) placed.push(left, top, right, y);
      entry.cover = entry.cover === undefined ? covered : lerp(entry.cover, covered, covered > entry.cover ? hideStep : coverStep);
      entry.el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -100%)`;
      entry.el.style.opacity = String(opacity * (1 - entry.cover));
      entry.visible = true;
    }
  }

  // How much of a ring screenshot sits behind a panel: 0 clear, 1 enough to dim it fully, null when
  // none of it is on screen. A grid of points across the plane is projected; points off screen or
  // behind the camera do not count, so a screenshot partly in view is judged by the part you can see.
  const sample = new THREE.Vector3();
  function screenCover(s) {
    const { width, height } = s.plane.geometry.parameters;
    let onScreen = 0;
    let under = 0;
    for (let ix = 0; ix < SCREEN_SAMPLES_X; ix += 1) {
      for (let iy = 0; iy < SCREEN_SAMPLES_Y; iy += 1) {
        const u = (ix + 0.5) / SCREEN_SAMPLES_X - 0.5;
        const v = (iy + 0.5) / SCREEN_SAMPLES_Y - 0.5;
        sample.set(u * width, v * height, 0).applyMatrix4(s.plane.matrixWorld).project(camera);
        if (sample.z > 1 || sample.z < -1 || Math.abs(sample.x) > 1 || Math.abs(sample.y) > 1) continue;
        onScreen += 1;
        const x = (sample.x + 1) / 2 * vw;
        const y = (1 - sample.y) / 2 * vh;
        if (panelRects.some(r => x >= r.left && x <= r.right && y >= r.top && y <= r.bottom)) under += 1;
      }
    }
    return onScreen ? smoothstep(SCREEN_OVERLAP_START, SCREEN_OVERLAP_FULL, under / onScreen) : null;
  }

  // Camera -------------------------------------------------------------------------------------------
  const camPos = new THREE.Vector3();
  const camTarget = new THREE.Vector3();
  const travelCtrl = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0);
  const forward = new THREE.Vector3();
  const right = new THREE.Vector3();
  function cameraAt(t) {
    const last = chapterNames.length - 1;
    const i = Math.min(last, Math.floor(t));
    const p = t - i;
    const name = chapterNames[i];
    const cfg = CAMERA[name];
    let fovKick = 0;
    const shiftOf = chapter => (CENTERED_CHAPTERS.has(chapter) ? 0 : FRAME_SHIFTS[chapter] ?? FRAME_SHIFT);
    let shift = shiftOf(name);
    let drop = NARROW_DROP[name] ?? 0;
    if (name === 'screens' && p < DWELL) {
      const sweep = easeInOut(p / DWELL) * (SCREENS.length - 1) / SCREENS.length * TAU;
      camPos.fromArray(cfg.from[0]);
      camTarget.set(Math.sin(sweep) * 10, 0, -Math.cos(sweep) * 10).add(v3(CENTER.screens));
    } else if (p < DWELL || i === last) {
      const a = easeInOut(clamp01(i === last ? p : p / DWELL));
      camPos.fromArray(cfg.from[0]).lerp(tmpVec.fromArray(cfg.to[0]), a);
      camTarget.fromArray(cfg.from[1]).lerp(tmpVec.fromArray(cfg.to[1]), a);
      if (name === 'screens') {
        const sweep = (SCREENS.length - 1) / SCREENS.length * TAU;
        camTarget.set(Math.sin(sweep) * 10, 0, -Math.cos(sweep) * 10).add(v3(CENTER.screens));
      }
    } else {
      const next = CAMERA[chapterNames[i + 1]];
      const b = easeInOut((p - DWELL) / (1 - DWELL));
      const endPos = tmpVec.fromArray(cfg.to[0]).clone();
      const startPos = new THREE.Vector3().fromArray(next.from[0]);
      travelCtrl.copy(endPos).add(startPos).multiplyScalar(0.5).add(new THREE.Vector3(0, TRAVEL_LIFT, 0));
      camPos.copy(endPos).multiplyScalar((1 - b) * (1 - b)).addScaledVector(travelCtrl, 2 * (1 - b) * b).addScaledVector(startPos, b * b);
      let fromTarget = new THREE.Vector3().fromArray(cfg.to[1]);
      if (name === 'screens') {
        const sweep = (SCREENS.length - 1) / SCREENS.length * TAU;
        fromTarget = new THREE.Vector3(Math.sin(sweep) * 10, 0, -Math.cos(sweep) * 10).add(v3(CENTER.screens));
      }
      camTarget.copy(fromTarget).lerp(tmpVec.fromArray(next.from[1]), easeInOut(clamp01(b * 1.25)));
      shift = lerp(shift, shiftOf(chapterNames[i + 1]), b);
      drop = lerp(drop, NARROW_DROP[chapterNames[i + 1]] ?? 0, b);
      fovKick = Math.sin(Math.PI * b);
    }
    return { shift, drop, fovKick };
  }

  // Loop ---------------------------------------------------------------------------------------------
  const pointer = { x: 0, y: 0, cx: 0, cy: 0 };
  let current = 0;
  let last = performance.now();
  let lastStep = -1;
  const apiTabs = [...document.querySelectorAll('#api [role="tab"]')];

  function frame(now) {
    if (stopped) return;
    requestAnimationFrame(frame);
    // The first callback can carry a timestamp from before the direct first call; a negative step
    // would push the camera below the first chapter.
    const dt = Math.min(MAX_FRAME_S, Math.max(0, (now - last) / 1000));
    last = now;
    const time = now / 1000;
    const progress = raw();
    const target = timeline(progress);
    current += (target - current) * (1 - Math.exp(-dt * SCROLL_EASE));
    if (Math.abs(target - current) < 0.0004) current = target;
    pointer.cx += (pointer.x - pointer.cx) * (1 - Math.exp(-dt * PARALLAX_EASE));
    pointer.cy += (pointer.y - pointer.cy) * (1 - Math.exp(-dt * PARALLAX_EASE));

    // Overlay visibility per chapter, straight from the scroll position. Worked out first, so the
    // layout reads below use this frame's visibility and still come before every write.
    const show = {};
    const showHud = {};
    chapterEls.forEach((el, i) => {
      const p = progress[i];
      const name = chapterNames[i];
      const isLast = i === chapterEls.length - 1;
      const tall = el.classList.contains('is-tall');
      // Tall chapters flow like a document: fully shown, but only while they are on screen.
      const inside = tall
        ? scrollY + vh > tops[i] && scrollY < tops[i] + heights[i]
        : scrollY >= tops[i] - vh * 0.5 && scrollY < tops[i] + heights[i];
      const fadeIn = i === 0 || tall ? 1 : smoothstep(COPY_IN[0], COPY_IN[1], p);
      const fadeOut = isLast || tall ? 1 : 1 - smoothstep(OUT[0], OUT[1], p);
      show[name] = inside ? fadeIn * fadeOut : 0;
      showHud[name] = inside ? (i === 0 || tall ? 1 : smoothstep(HUD_IN[0], HUD_IN[1], p)) * fadeOut : 0;
    });
    readLayout(show, showHud);
    chapterEls.forEach((el, i) => {
      const name = chapterNames[i];
      el.style.setProperty('--p', progress[i].toFixed(4));
      el.style.setProperty('--copy', show[name].toFixed(3));
      el.style.setProperty('--hud', showHud[name].toFixed(3));
      el.classList.toggle('is-live', show[name] > 0.5);
    });

    // Scroll steps through the endpoints while the API chapter is on screen.
    const apiIndex = chapterIndex('api');
    if (apiIndex >= 0 && apiTabs.length) {
      const p = progress[apiIndex];
      if (p > HUD_IN[1] && p < OUT[0]) {
        const step = Math.min(API_STEPS - 1, Math.floor(((p - HUD_IN[1]) / (OUT[0] - HUD_IN[1])) * API_STEPS));
        if (step !== lastStep) {
          lastStep = step;
          if (apiTabs[step].getAttribute('aria-selected') !== 'true') apiTabs[step].click();
        }
      } else {
        lastStep = -1;
      }
    }
    const activeKind = apiTabs.find(t => t.getAttribute('aria-selected') === 'true')?.dataset.kind;

    // Camera along the flight path.
    const { shift, drop, fovKick } = cameraAt(current);
    forward.copy(camTarget).sub(camPos).normalize();
    right.crossVectors(forward, up).normalize();
    const distance = camTarget.distanceTo(camPos);
    const halfH = Math.tan((camera.fov * Math.PI) / 360);
    if (wide) camTarget.addScaledVector(right, -distance * shift * halfH * camera.aspect);
    else camTarget.addScaledVector(up, distance * drop * halfH);
    camPos.addScaledVector(right, pointer.cx * PARALLAX).addScaledVector(up, -pointer.cy * PARALLAX * 0.6);
    camera.position.copy(camPos);
    camera.lookAt(camTarget);
    const fov = lerp(FOV, TRAVEL_FOV, fovKick);
    if (Math.abs(camera.fov - fov) > 0.01) {
      camera.fov = fov;
      camera.updateProjectionMatrix();
    }
    camera.updateMatrixWorld();

    // Only scenes near the camera's chapter are drawn.
    for (const [name, group] of Object.entries(groups)) {
      const idx = chapterIndex(groupChapter[name]);
      group.visible = idx < 0 || Math.abs(current - (idx + 0.35)) < VISIBLE_RANGE + (name === 'star' ? 1.4 : 0);
    }

    // Animation.
    for (const m of shaderMaterials) m.uniforms.uTime.value = time;
    gpu.position.y = Math.sin(time * 0.8) * 0.18;
    gpu.rotation.set(0.52 + pointer.cy * 0.12, -0.62 + time * 0.0 + pointer.cx * 0.25, 0.14);
    for (const fan of fans) fan.rotor.rotation.y += fan.speed * dt;
    chips.forEach((chip, i) => { chip.material.opacity = chip.material.userData.base * (0.55 + 0.45 * Math.sin(time * 2.1 + i * 1.7)); });
    die.material.opacity = die.material.userData.base * (0.8 + 0.2 * Math.sin(time * 3));
    coreIco.rotation.set(time * 0.25, time * 0.3, 0);
    coreOcta.rotation.set(-time * 0.15, -time * 0.2, time * 0.1);
    for (const p of planets) {
      p.shell.rotation.y += dt * 0.4;
      const targetScale = p.kind === activeKind ? 1.55 : 1;
      p.scale = lerp(p.scale, targetScale, 1 - Math.exp(-dt * 6));
      p.group.scale.setScalar(p.scale);
      const isActive = p.kind === activeKind;
      if (p.label.el.classList.contains('is-active') !== isActive) {
        p.label.el.classList.toggle('is-active', isActive);
        p.label.stale = true; // the active label is set larger
        // The endpoint shown in the panel keeps its label, even over the core's "/v1".
        p.label.priority = isActive ? ACTIVE_LABEL_PRIORITY : 0;
        labels.sort(byPriority);
      }
    }
    if (groups.scheduler.visible) updateLanes(dt, time);
    const moeIndex = chapterIndex('moe');
    if (groups.moe.visible && moeIndex >= 0) {
      paintTower(smoothstep(0.2, 0.55, progress[moeIndex]));
      moe.rotation.y = time * 0.12;
    }
    copyCube.position.copy(copyCurve.getPoint((time * 0.18) % 1));
    copyCube.rotation.set(time, time * 1.3, 0);
    const screensIndex = chapterIndex('screens');
    if (screensIndex >= 0 && current > screensIndex - 1.2) loadScreens();
    const screenStep = 1 - Math.exp(-dt * SCREEN_FADE_EASE);
    const dimStep = 1 - Math.exp(-dt * SCREEN_DIM_EASE);
    for (const s of screenPlanes) {
      // Out of view a screenshot keeps its dimming, so it never re-enters under the copy at full brightness.
      const behind = groups.screens.visible ? screenCover(s) : null;
      s.shown = lerp(s.shown, s.loaded ? 1 : 0, screenStep);
      if (behind !== null) {
        const goal = lerp(1, SCREEN_BEHIND_FACTOR, behind);
        s.fade = lerp(s.fade, goal, goal < s.fade ? dimStep : screenStep);
      }
      s.material.opacity = SCREEN_OPACITY * s.shown * s.fade;
      s.frame.material.opacity = s.frame.material.userData.base * s.fade;
    }
    billboard.quaternion.copy(camera.quaternion);
    const downloadIndex = chapterIndex('download');
    const approach = downloadIndex >= 0 ? clamp01(current - downloadIndex) : 0;
    // Diving into the star: a short white-gold burst early on, then a calm glow behind the downloads.
    starUniforms.uIntensity.value = 0.85 + approach * 0.35;
    bloom.strength = BLOOM_STRENGTH + approach * 0.25;
    root.style.setProperty('--flash', (Math.sin(Math.PI * smoothstep(0.02, 0.22, approach)) * 0.85).toFixed(3));

    updateLabels(show, dt);
    composer.render(dt);
  }

  // Events -------------------------------------------------------------------------------------------
  let resizeTimer = 0;
  addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(measure, 120);
  });
  addEventListener('pointermove', event => {
    pointer.x = event.clientX / Math.max(1, vw) - 0.5;
    pointer.y = event.clientY / Math.max(1, vh) - 0.5;
  }, { passive: true });
  new ResizeObserver(measure).observe(document.body);
  new MutationObserver(applyTheme).observe(root, { attributes: true, attributeFilter: ['data-theme'] });
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault();
    fallBack();
  });

  // In-page links, shared #links, back/forward and keyboard focus all land where a chapter's
  // overlay is visible, not at its first pixel where the overlay is still faded out.
  const chapterOf = id => document.getElementById(id)?.closest('[data-chapter]') ?? null;
  const smooth = () => (matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth');
  function goTo(chapter, behavior) {
    const i = chapterEls.indexOf(chapter);
    if (i >= 0) scrollTo({ top: dwellTop(i), behavior });
  }
  document.addEventListener('click', event => {
    if (stopped || event.defaultPrevented || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest('a[href^="#"]');
    const id = link?.getAttribute('href').slice(1);
    const chapter = id ? chapterOf(id) : null;
    if (!chapter) return;
    event.preventDefault();
    goTo(chapter, smooth());
    if (location.hash !== `#${id}`) history.pushState(null, '', `#${id}`);
  });
  const followHash = () => {
    const chapter = location.hash.length > 1 ? chapterOf(decodeURIComponent(location.hash.slice(1))) : null;
    if (chapter && !stopped) goTo(chapter, 'auto');
  };
  addEventListener('popstate', followHash);
  addEventListener('hashchange', followHash);
  addEventListener('load', followHash, { once: true }); // the browser's own fragment jump may come later
  document.addEventListener('focusin', event => {
    const chapter = event.target.closest?.('[data-chapter]');
    if (!stopped && chapter && !chapter.classList.contains('is-live')) goTo(chapter, 'auto');
  });

  document.body.prepend(canvas, labelLayer);
  measure();
  applyTheme();
  followHash();
  frame(performance.now());
  root.classList.add('world-ready');
}
