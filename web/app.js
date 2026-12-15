/* AI_singer Web UI - vanilla JS, no build step. */

const API = '';
const state = {
  voices: [],
  notes: [],
  selectedVoice: null,
  blendVoice: null,
  settings: null,
};

/* ------------------------------------------------------------------ utils */
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function api(path, opts = {}) {
  const res = await fetch(API + path, {
    headers: opts.body instanceof FormData ? {} : { 'Content-Type': 'application/json' },
    ...opts,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) {}
    throw new Error(`${res.status} ${detail}`);
  }
  const ct = res.headers.get('content-type') || '';
  return ct.includes('application/json') ? res.json() : res;
}

function show(el, data, kind) {
  const node = typeof el === 'string' ? $(el) : el;
  node.className = 'out' + (kind ? ' ' + kind : '');
  node.textContent = typeof data === 'string' ? data : JSON.stringify(data, null, 2);
}

function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') n.className = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined) n.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c == null) continue;
    n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return n;
}

/* ------------------------------------------------------------------- tabs */
function initTabs() {
  $$('.tab').forEach((t) =>
    t.addEventListener('click', () => {
      $$('.tab').forEach((x) => x.classList.toggle('active', x === t));
      $$('.panel').forEach((p) => p.classList.toggle('active', p.id === 'panel-' + t.dataset.tab));
      onTabShow(t.dataset.tab);
    })
  );
}

function onTabShow(tab) {
  if (tab === 'library' || tab === 'studio' || tab === 'blend') refreshVoices();
  if (tab === 'jobs') refreshJobs();
  if (tab === 'convert') refreshVoices();
  if (tab === 'dataset') { refreshDatasets(); }
}

/* ------------------------------------------------------------------ status */
async function refreshStatus() {
  try {
    const h = await api('/api/health');
    const pill = (id, text, cls) => {
      const n = $(id);
      n.textContent = text;
      n.className = 'pill' + (cls ? ' ' + cls : '');
    };
    pill('#pill-device', `device: ${h.device}`, 'ok');
    pill('#pill-model', `model: ${h.model_available ? 'ready' : 'missing'}`,
      h.model_available ? 'ok' : 'warn');
    pill('#pill-voices', `voices: ${h.voices}`);
    pill('#pill-phonemes', `phonemes: ${h.phonemes}`);
  } catch (e) {
    $('#pill-device').textContent = 'backend offline';
    $('#pill-device').className = 'pill err';
  }
}

/* ------------------------------------------------------------------ voices */
async function refreshVoices() {
  try {
    const data = await api('/api/voices');
    state.voices = data.voices || [];
  } catch (e) {
    state.voices = [];
  }
  renderVoiceSelects();
  renderVoiceCards();
  renderSeeds();
  refreshStatus();
}

function renderVoiceSelects() {
  const fill = (sel, { includeEmpty = false, emptyLabel = '—', filter = () => true } = {}) => {
    const node = $(sel);
    if (!node) return;
    const prev = node.value;
    node.innerHTML = '';
    if (includeEmpty) node.append(el('option', { value: '' }, emptyLabel));
    for (const v of state.voices.filter(filter)) {
      node.append(el('option', { value: v.name }, v.name + (v.isBlend ? ' (混合)' : '')));
    }
    if (prev && [...node.options].some((o) => o.value === prev)) node.value = prev;
  };
  fill('#synth-voice');
  fill('#voice-base', { includeEmpty: true, emptyLabel: '— 新建单声线 —' });
  fill('#blend-name', { filter: (v) => v.isBlend });
  fill('#blend-seed');
  fillSvcVoices();
}

// the replacement reference menu groups the library: blends first, then singles
function fillSvcVoices() {
  const node = $('#svc-voice');
  if (!node) return;
  const prev = node.value;
  node.innerHTML = '';
  node.append(el('option', { value: '' }, '— 选择声库声线 —'));
  const groups = [
    ['混合声线', state.voices.filter((v) => v.isBlend)],
    ['克隆声线', state.voices.filter((v) => !v.isBlend && v.kind === 'cloned')],
    ['其它声线', state.voices.filter((v) => !v.isBlend && v.kind !== 'cloned')],
  ];
  for (const [label, items] of groups) {
    if (!items.length) continue;
    const g = el('optgroup', { label });
    for (const v of items) g.append(el('option', { value: v.name }, v.name));
    node.append(g);
  }
  if (prev && [...node.options].some((o) => o.value === prev)) node.value = prev;
}

function typeBadge(v) {
  const kind = v.isBlend ? 'blend' : (v.kind || 'built');
  const label = { blend: '混合', cloned: '克隆', built: '自制', collected: '社区' }[kind] || kind;
  return el('span', { class: 'badge ' + kind }, label);
}

function renderVoiceCards() {
  const wrap = $('#voice-cards');
  wrap.innerHTML = '';
  if (!state.voices.length) {
    wrap.append(el('p', { class: 'hint' }, '声库为空。在克隆声线或声库制作里创建第一个声线。'));
    return;
  }
  for (const v of state.voices) {
    const weights = (v.seeds || []).map((s) => `${s.name} T${s.timbre} S${s.style}`).join(' · ');
    wrap.append(
      el('div', { class: 'card' },
        el('h4', {}, v.name, typeBadge(v)),
        el('div', { class: 'meta' },
          `id: ${v.id}\nmodel: ${v.model}\nlang: ${v.language}\nseeds: ${(v.seeds || []).length}\n${weights}`
        ),
        el('div', { class: 'actions' },
          el('button', { class: 'mini', onclick: () => { $('#synth-voice').value = v.name; document.querySelector('[data-tab="studio"]').click(); } }, '用于演唱'),
          el('button', { class: 'mini', onclick: () => conditionOf(v.name) }, '查看条件'),
          el('button', { class: 'mini danger', onclick: () => deleteVoice(v.name) }, '删除'),
        )
      )
    );
  }
}

async function createVoice() {
  const name = $('#voice-name').value.trim();
  if (!name) return alert('请填写声线名称');
  const base = $('#voice-base').value || null;
  try {
    await api('/api/voices', {
      method: 'POST',
      body: JSON.stringify({ name, base, language: $('#voice-lang').value }),
    });
    $('#voice-name').value = '';
    await refreshVoices();
  } catch (e) { alert('创建失败: ' + e.message); }
}

async function deleteVoice(name) {
  if (!confirm(`删除声线 ${name}?`)) return;
  try {
    await api('/api/voices/' + encodeURIComponent(name), { method: 'DELETE' });
    await refreshVoices();
  } catch (e) { alert('删除失败: ' + e.message); }
}

async function conditionOf(name) {
  try {
    const c = await api('/api/voices/' + encodeURIComponent(name) + '/condition');
    const short = { ...c, timbre: c.timbre.slice(0, 8), style: c.style.slice(0, 8) };
    alert(JSON.stringify(short, null, 2));
  } catch (e) { alert(e.message); }
}

/* ------------------------------------------------------------------- blend */
function renderSeeds() {
  const wrap = $('#blend-seeds');
  wrap.innerHTML = '';
  const v = state.voices.find((x) => x.name === $('#blend-name').value);
  state.blendVoice = v;
  if (!v || !v.seeds) { wrap.append(el('p', { class: 'hint' }, '选择一个混合声线。')); return; }
  for (const s of v.seeds) {
    wrap.append(
      el('div', { class: 'seed-row' },
        el('span', { class: 'name' }, s.name),
        el('input', { type: 'range', min: 0, max: 1, step: 0.01, value: s.timbre,
          oninput: (e) => updateSeed(v.name, s.ref, { timbre: +e.target.value }) }),
        el('span', { class: 'w' }, `T ${(+s.timbre).toFixed(2)}`),
        el('input', { type: 'range', min: 0, max: 1, step: 0.01, value: s.style,
          oninput: (e) => updateSeed(v.name, s.ref, { style: +e.target.value }) }),
        el('span', { class: 'w' }, `S ${(+s.style).toFixed(2)}`),
        el('button', { class: 'mini danger', onclick: () => removeSeed(v.name, s.ref) }, '移除'),
      )
    );
  }
  drawBlend(v);
}

async function updateSeed(voiceName, ref, changes) {
  try {
    await api(`/api/voices/${encodeURIComponent(voiceName)}/seeds/${encodeURIComponent(ref)}`, {
      method: 'PATCH', body: JSON.stringify(changes),
    });
    await refreshVoices();
  } catch (e) { alert(e.message); }
}

async function removeSeed(voiceName, ref) {
  try {
    await api(`/api/voices/${encodeURIComponent(voiceName)}/seeds/${encodeURIComponent(ref)}`, { method: 'DELETE' });
    await refreshVoices();
  } catch (e) { alert(e.message); }
}

async function addSeed() {
  const name = $('#blend-name').value;
  const seed = $('#blend-seed').value;
  if (!name || !seed) return alert('请选择混合声线与 seed');
  const body = {
    seed,
    timbre: +$('#blend-timbre').value,
    style: +$('#blend-style').value,
    link: $('#blend-link').checked,
  };
  try {
    await api(`/api/voices/${encodeURIComponent(name)}/seeds`, { method: 'POST', body: JSON.stringify(body) });
    await refreshVoices();
  } catch (e) { alert('加入失败: ' + e.message); }
}

async function previewBlend() {
  const v = state.blendVoice;
  if (!v) return;
  const seeds = v.seeds.map((s) => s.name);
  const weights = v.seeds.map((s) => s.timbre);
  try {
    const out = await api('/api/blends/preview', {
      method: 'POST',
      body: JSON.stringify({ seeds, weights, mode: $('#blend-mode').value }),
    });
    show('#blend-out', out, 'ok');
  } catch (e) { show('#blend-out', e.message, 'err'); }
}

async function exportCondition() {
  const v = state.blendVoice;
  if (!v) return;
  try {
    const c = await api('/api/voices/' + encodeURIComponent(v.name) + '/condition');
    show('#blend-out', { ...c, timbre: c.timbre.slice(0, 12), style: c.style.slice(0, 12) }, 'ok');
  } catch (e) { show('#blend-out', e.message, 'err'); }
}

function drawBlend(voice) {
  const c = $('#blend-canvas');
  if (!c) return;
  const ctx = c.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || 340, h = 220;
  c.width = w * dpr; c.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - 34;
  ctx.strokeStyle = '#2b3240'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.arc(cx, cy, R / 2, 0, Math.PI * 2); ctx.stroke();

  const seeds = voice?.seeds || [];
  if (!seeds.length) {
    ctx.fillStyle = '#8b93a7'; ctx.font = '12px Segoe UI'; ctx.textAlign = 'center';
    ctx.fillText('无配方', cx, cy);
    return;
  }
  const n = seeds.length;
  const colors = ['#6ea8fe', '#a78bfa', '#34d399', '#fbbf24', '#f87171', '#22d3ee'];
  seeds.forEach((s, i) => {
    const ang = (i / n) * Math.PI * 2 - Math.PI / 2;
    const r = R * (0.35 + 0.65 * Math.min(1, s.timbre + s.style));
    const x = cx + Math.cos(ang) * r, y = cy + Math.sin(ang) * r;
    ctx.strokeStyle = colors[i % colors.length] + '88';
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke();
    ctx.fillStyle = colors[i % colors.length];
    ctx.beginPath(); ctx.arc(x, y, 6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#e6e9ef'; ctx.font = '11px Segoe UI'; ctx.textAlign = 'center';
    ctx.fillText(s.name.slice(0, 10), x, y - 11);
  });
  ctx.fillStyle = '#6ea8fe';
  ctx.beginPath(); ctx.arc(cx, cy, 5, 0, Math.PI * 2); ctx.fill();
}

/* -------------------------------------------------------------- piano roll */
const ROLL = { minPitch: 48, maxPitch: 84, rowH: 12, pxPerSec: 160, padding: 40 };

function initRoll() {
  const c = $('#piano-roll');
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || 900;
  const h = ROLL.rowH * (ROLL.maxPitch - ROLL.minPitch + 1) + 10;
  c.width = w * dpr; c.height = h * dpr; c.style.height = h + 'px';
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  c.addEventListener('click', (e) => {
    const rect = c.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const sec = Math.max(0, (x - ROLL.padding) / ROLL.pxPerSec);
    const pitch = ROLL.maxPitch - Math.round((y - 5) / ROLL.rowH);
    const dup = state.notes.find((n) => Math.abs(n.start - sec) < 0.06 && n.pitch === pitch);
    if (dup) return drawRoll(); // a click on an existing note is a no-op
    state.notes.push({
      start: +sec.toFixed(3), pitch,
      duration: Math.max(0.05, +$('#note-dur').value || 0.5),
      lyric: $('#note-lyric').value || 'la',
    });
    drawRoll();
  });

  c.addEventListener('dblclick', (e) => {
    const rect = c.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const sec = (x - ROLL.padding) / ROLL.pxPerSec;
    const pitch = ROLL.maxPitch - Math.round((y - 5) / ROLL.rowH);
    const idx = state.notes.findIndex(
      (n) => pitch === n.pitch && sec >= n.start && sec <= n.start + n.duration
    );
    if (idx >= 0) { state.notes.splice(idx, 1); drawRoll(); }
  });

  drawRoll();
}

function drawRoll() {
  const c = $('#piano-roll');
  const ctx = c.getContext('2d');
  const w = c.clientWidth, h = ROLL.rowH * (ROLL.maxPitch - ROLL.minPitch + 1) + 10;
  ctx.clearRect(0, 0, w, h);

  for (let p = ROLL.minPitch; p <= ROLL.maxPitch; p++) {
    const y = 5 + (ROLL.maxPitch - p) * ROLL.rowH;
    const isBlack = [1, 3, 6, 8, 10].includes(p % 12);
    ctx.fillStyle = p % 12 === 0 ? '#1d2530' : (isBlack ? '#141a22' : '#181f28');
    ctx.fillRect(0, y, w, ROLL.rowH);
    if (p % 12 === 0) {
      ctx.fillStyle = '#8b93a7'; ctx.font = '10px monospace'; ctx.textAlign = 'left';
      ctx.fillText('C' + (Math.floor(p / 12) - 1), 4, y + 10);
    }
  }
  ctx.strokeStyle = '#222a35'; ctx.lineWidth = 1;
  for (let s = 0; s < w / ROLL.pxPerSec; s++) {
    const x = ROLL.padding + s * ROLL.pxPerSec;
    ctx.globalAlpha = s % 4 === 0 ? 0.9 : 0.35;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  ctx.globalAlpha = 1;

  for (const n of state.notes) {
    const x = ROLL.padding + n.start * ROLL.pxPerSec;
    const y = 5 + (ROLL.maxPitch - n.pitch) * ROLL.rowH;
    const wdt = Math.max(8, n.duration * ROLL.pxPerSec);
    const grad = ctx.createLinearGradient(x, y, x, y + ROLL.rowH);
    grad.addColorStop(0, '#7fb2ff'); grad.addColorStop(1, '#4f8ef7');
    ctx.fillStyle = grad;
    roundRect(ctx, x, y + 1, wdt, ROLL.rowH - 2, 3);
    ctx.fill();
    if (wdt > 22) {
      ctx.fillStyle = '#0b0e13'; ctx.font = '10px Segoe UI'; ctx.textAlign = 'left';
      ctx.fillText(n.lyric, x + 4, y + ROLL.rowH - 3);
    }
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/* --------------------------------------------------------------- synthesis */
function buildScore() {
  if (!state.notes.length) return null;
  const sorted = [...state.notes].sort((a, b) => a.start - b.start);
  const notes = [];
  let cursor = 0;
  for (const n of sorted) {
    if (n.start > cursor + 0.01) {
      notes.push({ pitch: 60, duration: +(n.start - cursor).toFixed(3), lyric: '' });
    }
    notes.push({ pitch: n.pitch, duration: n.duration, lyric: n.lyric });
    cursor = n.start + n.duration;
  }
  return { notes, language: 'zh', tempo: 120 };
}

async function planOnly() {
  const score = buildScore();
  if (!score) return show('#plan-out', '请先在钢琴卷帘上添加音符');
  try {
    const out = await api('/api/plan', { method: 'POST', body: JSON.stringify(score) });
    $('#plan-out').textContent = `${out.frames} 帧 / ${out.duration.toFixed(2)}s · ${out.phonemes.join(' ')}`;
  } catch (e) { $('#plan-out').textContent = e.message; }
}

async function synthesize() {
  const score = buildScore();
  if (!score) return alert('请先在钢琴卷帘上添加音符');
  const voice = $('#synth-voice').value;
  if (!voice) return alert('请选择声线');
  const body = {
    score,
    voice,
    control: $('#synth-control').value,
    pitch_shift: +$('#synth-shift').value || 0,
    auto_shift: $('#synth-auto').checked,
    n_steps: +$('#synth-steps').value || null,
    cfg: +$('#synth-cfg').value,
  };
  const btn = $('#btn-synth');
  btn.disabled = true; btn.textContent = '合成中…';
  try {
    const res = await api('/api/synthesize', { method: 'POST', body: JSON.stringify(body) });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    $('#player').src = url;
    $('#player').play().catch(() => {});
    show('#synth-out', {
      duration: res.headers.get('X-Duration'),
      phonemes: JSON.parse(res.headers.get('X-Phonemes') || '[]'),
      output: res.headers.get('X-Output-Path'),
    }, 'ok');
  } catch (e) {
    show('#synth-out', e.message, 'err');
  } finally {
    btn.disabled = false; btn.textContent = '合成并播放';
  }
}

/* ------------------------------------------------------------------- clone */
async function cloneVoice() {
  const name = $('#clone-name').value.trim();
  const file = $('#clone-file').files[0];
  if (!name) return alert('请填写声线名称');
  if (!file) return alert('请选择参考音频');
  const fd = new FormData();
  fd.append('name', name);
  fd.append('language', 'zh');
  fd.append('file', file);
  try {
    const out = await api('/api/clone/upload', { method: 'POST', body: fd });
    show('#clone-out', out, 'ok');
    await refreshVoices();
  } catch (e) { show('#clone-out', e.message, 'err'); }
}

async function analyzeReference() {
  const file = $('#clone-file').files[0];
  if (!file) return alert('请选择参考音频');
  const fd = new FormData();
  fd.append('file', file);
  try {
    const out = await api('/api/clone/analyze', { method: 'POST', body: fd });
    show('#clone-out', out, 'ok');
  } catch (e) { show('#clone-out', e.message, 'err'); }
}

/* ----------------------------------------------------------------- dataset */
async function refreshDatasets() {
  const wrap = $('#ds-cards');
  try {
    const data = await api('/api/datasets');
    wrap.innerHTML = '';
    const sel = $('#train-dataset');
    sel.innerHTML = '';
    if (!data.datasets.length) {
      wrap.append(el('p', { class: 'hint' }, '还没有数据集。'));
      return;
    }
    for (const d of data.datasets) {
      sel.append(el('option', { value: d.name }, d.name));
      wrap.append(
        el('div', { class: 'card' },
          el('h4', {}, d.name),
          el('div', { class: 'meta' },
            `utterances: ${d.utterances}\nphonemes: ${d.phonemes}\nseconds: ${d.seconds}\nlanguages: ${(d.languages || []).join(', ')}`
          )
        )
      );
    }
  } catch (e) { wrap.append(el('p', { class: 'hint' }, e.message)); }
}

async function importDataset() {
  const name = $('#ds-name').value.trim();
  const folder = $('#ds-folder').value.trim();
  const metadata = $('#ds-meta').value.trim();
  if (!name || !folder || !metadata) return alert('请填写数据集名称、音频目录与标注 CSV');
  try {
    const job = await api('/api/datasets/import', {
      method: 'POST',
      body: JSON.stringify({ name, folder, metadata, language: $('#ds-lang').value }),
    });
    show('#ds-out', job, 'ok');
    await refreshJobs();
  } catch (e) { show('#ds-out', e.message, 'err'); }
}

async function startTraining() {
  const dataset = $('#train-dataset').value;
  const voice = $('#train-voice').value.trim();
  if (!dataset || !voice) return alert('请选择数据集并填写声库名称');
  try {
    const job = await api('/api/train', {
      method: 'POST',
      body: JSON.stringify({
        dataset, voice,
        epochs: +$('#train-epochs').value || 100,
        batch_size: +$('#train-batch').value || 4,
        learning_rate: +$('#train-lr').value || 1e-4,
      }),
    });
    show('#ds-out', job, 'ok');
    await refreshJobs();
  } catch (e) { show('#ds-out', e.message, 'err'); }
}

/* -------------------------------------------------------------------- jobs */
async function refreshJobs() {
  const wrap = $('#job-cards');
  try {
    const data = await api('/api/jobs');
    wrap.innerHTML = '';
    if (!data.jobs.length) { wrap.append(el('p', { class: 'hint' }, '暂无任务。')); return; }
    for (const j of data.jobs) {
      const out = j.result && j.result.output_path;
      const url = out ? `/api/audio?path=${encodeURIComponent(out)}` : null;
      wrap.append(
        el('div', { class: 'card' },
          el('h4', {}, `${j.kind}`, el('span', { class: 'badge ' + (j.state === 'settled' ? 'clone' : '') }, j.state)),
          el('div', { class: 'meta' }, `id: ${j.id}\nprogress: ${(j.progress * 100).toFixed(0)}%\n${j.message}${j.error ? '\nerror: ' + j.error : ''}`),
          el('progress', { max: 1, value: j.progress }),
          url ? el('audio', { controls: '', src: url }) : null,
          j.state === 'settled' ? el('div', { class: 'meta' }, JSON.stringify(j.result).slice(0, 300)) : null
        )
      );
    }
  } catch (e) {
    wrap.innerHTML = '';
    wrap.append(el('p', { class: 'hint' }, e.message));
  }
}

/* ------------------------------------------------------------ vocal replace */
async function pollJob(jobId, onTick, { intervalMs = 2000, timeoutMs = 3600000 } = {}) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const j = await api(`/api/jobs/${jobId}`);
    if (onTick) onTick(j);
    if (j.state === 'settled' || j.state === 'failed') return j;
    if (Date.now() > deadline) throw new Error('任务超时，请到「任务」页查看');
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}

async function startConversion() {
  const source = $('#svc-source').value.trim();
  const picked = $('#svc-voice').value;
  let reference = picked || $('#svc-reference').value.trim();
  const file = $('#svc-file').files[0];
  if (!source) return alert('请填写源人声路径');
  const btn = $('#btn-convert');
  btn.disabled = true; btn.textContent = '替换中…';
  try {
    // precedence: an uploaded clip, then the picked library voice, then a path
    if (file) {
      show('#svc-out', '正在上传参考音频…');
      const fd = new FormData();
      fd.append('name', `clip-${Date.now().toString(36)}`);
      fd.append('language', 'zh');
      fd.append('file', file);
      const v = await api('/api/clone/upload', { method: 'POST', body: fd });
      reference = v.audio_path;
    }
    if (!reference) return alert('请选择声库声线、填写参考音频路径，或上传参考音频');
    const job = await api('/api/convert', {
      method: 'POST',
      body: JSON.stringify({
        source, reference,
        pitch_shift: +$('#svc-shift').value || 0,
        auto_shift: $('#svc-auto').checked,
        n_steps: +$('#svc-steps').value || 32,
        cfg: +$('#svc-cfg').value || 3,
        segment_seconds: +$('#svc-segment').value || 20,
      }),
    });
    show('#svc-out', `任务 ${job.id} 已提交，正在渲染…`);
    const final = await pollJob(job.id, (j) => {
      btn.textContent = j.state === 'queued' ? '排队中…' : `替换中… ${(j.progress * 100).toFixed(0)}%`;
      if (j.message) show('#svc-out', `${(j.progress * 100).toFixed(0)}%  ${j.message}`);
    });
    if (final.state === 'failed') throw new Error(final.error || '替换失败');

    const outPath = final.result.output_path;
    const url = `/api/audio?path=${encodeURIComponent(outPath)}`;
    const player = $('#svc-player');
    player.src = url;
    player.play().catch(() => {});
    const link = $('#svc-download');
    link.href = url;
    link.download = outPath.split(/[\\/]/).pop();
    link.hidden = false;
    show('#svc-out', {
      时长: final.result.duration,
      分段数: final.result.segments,
      移调: final.result.pitch_shift,
      输出: outPath,
    }, 'ok');
    await refreshJobs();
  } catch (e) {
    show('#svc-out', e.message, 'err');
  } finally {
    btn.disabled = false; btn.textContent = '开始替换';
  }
}

/* -------------------------------------------------------------------- init */
function bind() {
  $('#btn-create-voice').addEventListener('click', createVoice);
  $('#btn-refresh-voices').addEventListener('click', refreshVoices);
  $('#btn-clear-notes').addEventListener('click', () => { state.notes = []; drawRoll(); });
  $('#btn-demo-score').addEventListener('click', () => {
    const demo = [
      [60, 0.5, '小'], [62, 0.5, '星'], [64, 0.5, '星'], [65, 1.0, '亮'],
      [67, 0.5, 'he'], [65, 0.5, 'llo'], [64, 0.5, 'wor'], [62, 0.5, 'ld'], [60, 1.0, 'la'],
    ];
    state.notes = []; let t = 0;
    for (const [p, d, l] of demo) { state.notes.push({ start: t, pitch: p, duration: d, lyric: l }); t += d; }
    drawRoll();
  });
  $('#btn-synth').addEventListener('click', synthesize);
  $('#btn-plan').addEventListener('click', planOnly);
  $('#btn-blend-add').addEventListener('click', addSeed);
  $('#btn-blend-preview').addEventListener('click', previewBlend);
  $('#btn-blend-condition').addEventListener('click', exportCondition);
  $('#btn-clone').addEventListener('click', cloneVoice);
  $('#btn-analyze').addEventListener('click', analyzeReference);
  $('#btn-ds-import').addEventListener('click', importDataset);
  $('#btn-ds-refresh').addEventListener('click', refreshDatasets);
  $('#btn-train').addEventListener('click', startTraining);
  $('#btn-convert').addEventListener('click', startConversion);
  $('#btn-refresh-jobs').addEventListener('click', refreshJobs);

  $('#blend-name').addEventListener('change', renderSeeds);
  $('#blend-timbre').addEventListener('input', (e) => {
    $('#blend-timbre-val').textContent = (+e.target.value).toFixed(2);
    if ($('#blend-link').checked) {
      $('#blend-style').value = e.target.value;
      $('#blend-style-val').textContent = (+e.target.value).toFixed(2);
    }
  });
  $('#blend-style').addEventListener('input', (e) => {
    $('#blend-style-val').textContent = (+e.target.value).toFixed(2);
  });
  $('#blend-link').addEventListener('change', (e) => {
    if (e.target.checked) {
      $('#blend-style').value = $('#blend-timbre').value;
      $('#blend-style-val').textContent = (+$('#blend-timbre').value).toFixed(2);
    }
  });
  window.addEventListener('resize', () => { drawRoll(); drawBlend(state.blendVoice); });
}

async function main() {
  initTabs();
  bind();
  initRoll();
  await refreshVoices();
  await refreshStatus();
  setInterval(refreshStatus, 15000);
}

main().catch((e) => console.error(e));
