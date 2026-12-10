// The interactive view of the inner loop: three views with one camera, from the files of assets/make_page.py.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const CASES = [
  { id: 252, note: 'the scan of the animation' },
  { id: 669, note: 'close to the median Dice' },
  { id: 621, note: '12 outlets, the most of the test set' },
  { id: 995, note: 'lowest Dice of the 160 test scans' },
];
const DISPLAY_HU = [-100, 700];        // grey window of the two image views
const STEP_MS = 900;                   // one gradient step when playing
const $ = id => document.getElementById(id);

// ---------------------------------------------------------------------------------------------------- scenes
const canvas = $('canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.autoClear = false;

// patient coordinates (RAS, mm): the head is up, the view is from the front
const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 4000);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, canvas);
controls.minZoom = 0.4;
controls.maxZoom = 60;

// image views: every sample is a point, and the brightest one along the line of sight is kept
const pointMaterial = new THREE.ShaderMaterial({
  uniforms: { size: { value: 2 }, lo: { value: 0 }, hi: { value: 1 } },
  vertexShader: `
    attribute float value;
    uniform float size, lo, hi;
    varying float grey;
    void main() {
      grey = clamp((value - lo) / (hi - lo), 0.0, 1.0);
      gl_PointSize = size;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }`,
  fragmentShader: `
    varying float grey;
    void main() { gl_FragColor = vec4(vec3(grey), 1.0); }`,
  blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
  depthTest: false, depthWrite: false, transparent: true,
});
const ctPoints = new THREE.Points(new THREE.BufferGeometry(), pointMaterial);
const decodedPoints = new THREE.Points(new THREE.BufferGeometry(), pointMaterial);
ctPoints.frustumCulled = decodedPoints.frustumCulled = false;
const ctScene = new THREE.Scene().add(ctPoints);
const decodedScene = new THREE.Scene().add(decodedPoints);

// geometry view: the surface under a light at the camera
const surfaceMaterial = kind => new THREE.MeshPhongMaterial({
  color: kind, specular: 0x2a2a2a, shininess: 30, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
});
const WALL = surfaceMaterial(0xdb5447), CAPPED = [WALL, surfaceMaterial(0xfabf2e), surfaceMaterial(0x2b6bc7)];
const surface = new THREE.Mesh(new THREE.BufferGeometry(), WALL);
const wire = new THREE.Mesh(surface.geometry, new THREE.MeshBasicMaterial({ color: 0x2a1a18, wireframe: true, transparent: true }));
const tokenMaterial = new THREE.MeshLambertMaterial({ color: 0x3a3a3a, depthTest: false });
const tokenShape = new THREE.SphereGeometry(0.5, 12, 8);
const light = new THREE.DirectionalLight(0xffffff, 2.2);
const geometryScene = new THREE.Scene().add(surface, wire, light, light.target, new THREE.AmbientLight(0xffffff, 1.0));
surface.frustumCulled = wire.frustumCulled = false;

const PANELS = [...document.querySelectorAll('.panel')].map((el, i) =>
  ({ el, scene: [ctScene, decodedScene, geometryScene][i], background: i < 2 ? 0x000000 : 0xffffff }));

// ---------------------------------------------------------------------------------------------------- data
const TYPES = { uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array };
const loaded = new Map();

async function get(url, as) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r[as]();
}

async function load(id) {
  const meta = await get(`data/${id}.json`, 'json');
  const bytes = await get(`data/${id}.bin`, 'arrayBuffer');
  const array = name => {
    const a = meta.arrays[name], T = TYPES[a.dtype], n = a.shape.reduce((p, q) => p * q, 1);
    return new T(bytes.slice(a.offset, a.offset + n * T.BYTES_PER_ELEMENT));
  };

  // positions: 16 bits over the bounding cube of the case -> mm about the centre of the sampled voxels
  const q = array('points'), lo = [65535, 65535, 65535], hi = [0, 0, 0];
  for (let i = 0; i < q.length; i++) { lo[i % 3] = Math.min(lo[i % 3], q[i]); hi[i % 3] = Math.max(hi[i % 3], q[i]); }
  const centre = lo.map((l, j) => (l + hi[j]) / 2), extent = lo.map((l, j) => (hi[j] - l) * meta.step_mm);
  const mm = u => {
    const x = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) x[i] = (u[i] - centre[i % 3]) * meta.step_mm;
    return x;
  };
  const mesh = name => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(mm(array(`${name}_vertices`)), 3));
    g.setIndex(new THREE.BufferAttribute(array(`${name}_faces`), 1));
    g.computeVertexNormals();
    return g;
  };
  const samples = (position, values) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', position);
    g.setAttribute('value', new THREE.BufferAttribute(values, 1, true));
    return g;
  };

  const position = new THREE.BufferAttribute(mm(q), 3), n = q.length / 3, decoded = array('decoded');
  const capped = mesh('capped');
  let start = 0;
  meta.capped.faces.forEach((count, kind) => { capped.addGroup(start, 3 * count, kind); start += 3 * count; });

  const t = mm(array('tokens')), tokens = new THREE.InstancedMesh(tokenShape, tokenMaterial, t.length / 3), m = new THREE.Matrix4();
  for (let i = 0; i < t.length / 3; i++) tokens.setMatrixAt(i, m.makeTranslation(t[3 * i], t[3 * i + 1], t[3 * i + 2]));
  tokens.renderOrder = 1;
  tokens.frustumCulled = false;

  return {
    meta, extent, tokens, capped,
    ct: samples(position, array('ct')),
    decoded: meta.psnr.map((_, k) => samples(position, decoded.subarray(k * n, (k + 1) * n))),
    surfaces: meta.psnr.map((_, k) => mesh(`surface${k}`)),
  };
}

// ---------------------------------------------------------------------------------------------------- state
const state = { id: null, view: null, k: 0, timer: null };
let mmPerPixel = 1, pending = false;

function fit() {
  // the sampled voxels fill the smallest view
  if (!state.view) return;
  const [ex, ey, ez] = state.view.extent, across = Math.max(ex, ey);
  mmPerPixel = 1.04 * Math.max(...PANELS.map(({ el }) => Math.max(across / el.clientWidth, ez / el.clientHeight)));
}

function resetView() {
  fit();
  controls.target.set(0, 0, 0);
  camera.position.set(0, 600, 0);
  camera.zoom = 1;
  controls.update();
  draw();
}

function frustum(w, h) {
  camera.left = -w * mmPerPixel / 2; camera.right = w * mmPerPixel / 2;
  camera.top = h * mmPerPixel / 2; camera.bottom = -h * mmPerPixel / 2;
  camera.updateProjectionMatrix();
}

function render() {
  pending = false;
  const box = canvas.getBoundingClientRect();
  if (renderer.domElement.width !== Math.floor(box.width * renderer.getPixelRatio()) ||
      renderer.domElement.height !== Math.floor(box.height * renderer.getPixelRatio())) renderer.setSize(box.width, box.height, false);
  camera.updateMatrixWorld();
  light.position.copy(camera.position);
  light.target.position.copy(controls.target);
  light.target.updateMatrixWorld();
  const pixelsPerMm = camera.zoom / mmPerPixel;
  pointMaterial.uniforms.size.value = Math.max(1.6, 0.8 * pixelsPerMm) * renderer.getPixelRatio();
  wire.material.opacity = Math.min(0.85, Math.max(0.1, pixelsPerMm / 30));    // from afar the edges would paint the surface dark

  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, box.width, box.height);
  renderer.setClearColor(0xd9dce1);
  renderer.clear();
  renderer.setScissorTest(true);
  for (const { el, scene, background } of PANELS) {
    const r = el.getBoundingClientRect(), x = r.left - box.left, y = box.bottom - r.bottom;
    renderer.setViewport(x, y, r.width, r.height);
    renderer.setScissor(x, y, r.width, r.height);
    renderer.setClearColor(background);
    renderer.clear();
    if (!state.view) continue;
    frustum(r.width, r.height);
    renderer.render(scene, camera);
  }
  frustum(box.width, box.height);          // what the controls measure a drag against
}

function draw() {
  if (!pending) { pending = true; requestAnimationFrame(render); }
}

function update() {
  const { view, k } = state, last = view.meta.psnr.length - 1;
  $('caps').disabled = k !== last;
  const capped = k === last && $('caps').checked;

  decodedPoints.geometry = view.decoded[k];
  surface.geometry = wire.geometry = capped ? view.capped : view.surfaces[k];
  surface.material = capped ? CAPPED : WALL;
  wire.visible = $('wire').checked;
  view.tokens.visible = $('tokens').checked;

  for (const b of $('steps').children) b.setAttribute('aria-pressed', String(Number(b.dataset.k) === k));
  const m = view.meta, n = m.voxels_per_step.toLocaleString('en-US');
  $('tag-ct').textContent = `${last} draws of ${n} voxels`;
  $('tag-decoded').textContent = k ? `after gradient step ${k} of ${last}` : 'learned initial latents';
  $('tag-surface').textContent = capped ? 'clipped and capped' : k ? `after gradient step ${k} of ${last}` : 'learned initial latents';
  const what = k ? `After gradient step ${k} of ${last}` : 'Step 0, the learned initial latents (the same for every scan)';
  const mesh = capped
    ? `${m.capped.faces.reduce((a, b) => a + b).toLocaleString('en-US')} triangles with flat caps on ${m.capped.inlets} inlets and ${m.capped.outlets} outlets`
    : `${m.faces[k].toLocaleString('en-US')} triangles`;
  $('readout').textContent = `${what}: decoded image PSNR ${m.psnr[k].toFixed(1)} dB at held-out voxels, lumen Dice ${m.dice[k].toFixed(2)}, ${mesh}.`;
  draw();
}

function step(k) {
  state.k = Math.max(0, Math.min(state.view.meta.psnr.length - 1, k));
  update();
}

function stop() {
  clearInterval(state.timer);
  state.timer = null;
  $('play').textContent = 'Play the fit';
}

function play() {
  if (state.timer) return stop();
  if (!state.view) return;
  const last = state.view.meta.psnr.length - 1;
  step(0);
  $('play').textContent = 'Pause';
  state.timer = setInterval(() => {
    step(state.k + 1);
    if (state.k === last) stop();
  }, STEP_MS);
}

async function select(id, autoplay) {
  stop();
  state.id = id;
  for (const b of $('cases').children) b.setAttribute('aria-pressed', String(Number(b.dataset.id) === id));
  $('status').hidden = false;
  $('status').textContent = `Loading case ${id}…`;
  try {
    if (!loaded.has(id)) loaded.set(id, load(id));
    const view = await loaded.get(id);
    if (state.id !== id) return;             // another scan was chosen while this one loaded
    if (state.view) geometryScene.remove(state.view.tokens);
    state.view = view;
    geometryScene.add(view.tokens);
    ctPoints.geometry = view.ct;
    const [h0, h1] = view.meta.hu_window;
    pointMaterial.uniforms.lo.value = (DISPLAY_HU[0] - h0) / (h1 - h0);
    pointMaterial.uniforms.hi.value = (DISPLAY_HU[1] - h0) / (h1 - h0);

    $('steps').replaceChildren(...view.meta.psnr.map((p, k) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.k = k;
      b.innerHTML = `<b>Step ${k}</b><small>PSNR ${p.toFixed(1)} dB</small><small>Dice ${view.meta.dice[k].toFixed(2)}</small>`;
      b.addEventListener('click', () => { stop(); step(k); });
      return b;
    }));
    $('status').hidden = true;
    resetView();
    step(view.meta.psnr.length - 1);
    if (autoplay) play();
  } catch (e) {
    loaded.delete(id);
    if (state.id === id) $('status').textContent = `Case ${id} could not be loaded (${e.message}).`;
  }
}

// ---------------------------------------------------------------------------------------------------- controls
$('cases').replaceChildren(...CASES.map(({ id, note }) => {
  const b = document.createElement('button');
  b.type = 'button';
  b.dataset.id = id;
  b.innerHTML = `<b>Case ${id}</b><small>${note}</small>`;
  b.addEventListener('click', () => select(id, false));
  return b;
}));
$('play').addEventListener('click', play);
$('reset').addEventListener('click', resetView);
for (const id of ['tokens', 'wire', 'caps']) $(id).addEventListener('change', () => state.view && update());
document.addEventListener('keydown', e => {
  if (!state.view || e.target.closest('input, button, a') || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { stop(); step(state.k + (e.key === 'ArrowRight' ? 1 : -1)); e.preventDefault(); }
});
controls.addEventListener('change', draw);
new ResizeObserver(() => { fit(); draw(); }).observe($('stage'));

select(CASES[0].id, !window.matchMedia('(prefers-reduced-motion: reduce)').matches);
