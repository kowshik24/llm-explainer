import { build, softmax, topIndices, Trainer, explained, auc } from './engine.js';

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const pct = (p, digits = 1) => (100 * p).toFixed(digits) + '%';
const peak = a => a.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-6);
const frame = () => new Promise(done => setTimeout(done));

const EXAMPLES = ['Mia saw that the fox was', 'Mia saw that the pie was', 'Mia saw that the boy was', 'Suddenly the fox was', 'Once upon a time, there was a little'];
const OTHERS = ['boy', 'girl', 'man', 'king', 'dragon', 'robot', 'toy', 'tree'];
const FLOW_ROWS = 9, MATRIX_ROWS = 12;

let tok, model, original, manifest;
// Everything on the page is drawn from this state.
const S = { ids: [], run: null, logits: null, temperature: 1, focus: null, token: null, block: 1, head: 0, pair: null,
  sae: null, feature: 0, off: new Set(), strength: 0, opening: 'Mia saw that the', others: false, words: [], writing: false };

const last = () => S.ids.length - 1;
const stateAt = (run, layer, t) => run.states[layer].subarray(t * model.d, (t + 1) * model.d);
const tokenHTML = id => {
  if (id === tok.eos) return '<span class="tok">start</span>';
  const s = tok.decode([id]).replace(/\n/g, '↵');
  return `<span class="tok">${s[0] === ' ' ? '<span class="sp">·</span>' + esc(s.slice(1)) : esc(s)}</span>`;
};
const tokenText = id => id === tok.eos ? 'start' : tok.decode([id]).trim() || 'space';

// ---------- small drawing helpers ----------

const mix = (rgb, a) => rgb.map(c => 255 + (c - 255) * a);
const signed = (v, max) => mix(v < 0 ? [208, 66, 31] : [22, 104, 208], .05 + .95 * Math.min(1, Math.abs(v) / max));
const violet = w => mix([60, 50, 200], Math.min(1, w));

function paint(canvas, values, columns, color) {
  canvas.width = columns;
  canvas.height = values.length / columns;
  const g = canvas.getContext('2d'), image = g.createImageData(canvas.width, canvas.height);
  values.forEach((v, i) => image.data.set([...color(v, i), 255], i * 4));
  g.putImageData(image, 0, 0);
  canvas.style.imageRendering = 'pixelated';
}

const tip = $('tip');
function showTip(text, x, y) {
  tip.textContent = text;
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = Math.max(6, Math.min(innerWidth - box.width - 6, x - box.width / 2)) + 'px';
  tip.style.top = (y - box.height - 12 < 0 ? y + 20 : y - box.height - 12) + 'px';
}
addEventListener('pointermove', e => {
  const el = e.target.closest?.('[data-tip]');
  if (el) showTip(el.dataset.tip, e.clientX, e.clientY); else tip.hidden = true;
});
addEventListener('focusin', e => {
  if (!e.target.dataset?.tip || !e.target.matches(':focus-visible')) return;
  const b = e.target.getBoundingClientRect();
  showTip(e.target.dataset.tip, b.left + b.width / 2, b.top);
});
addEventListener('focusout', () => tip.hidden = true);
addEventListener('scroll', () => tip.hidden = true, { passive: true });

// Redraws replace elements, so put keyboard focus back on the equivalent control.
function draw(id, html) {
  const box = $(id), active = document.activeElement, key = box.contains(active) && active.dataset.key;
  box.innerHTML = html;
  if (key) box.querySelector(`[data-key="${CSS.escape(key)}"]`)?.focus({ preventScroll: true });
  return box;
}
const onClick = (id, handler) => $(id).addEventListener('click', e => {
  const button = e.target.closest('button');
  if (button && !button.disabled) handler(button.dataset, button);
});

// ---------- running the model ----------

function setText(text, wave = false) {
  $('text').value = text;
  update(wave);
}

function update(wave = false) {
  const text = $('text').value;
  $('text').style.height = 'auto';
  $('text').style.height = $('text').scrollHeight + 'px';
  S.ids = tok.encode(text).slice(-model.maxTokens);
  if (!S.ids.length) S.ids = [tok.eos];   // an empty box means: begin a new story
  S.run = model.forward(S.ids);
  S.logits = model.logits(S.run);
  S.z = S.sae.encode(stateAt(S.run, S.sae.layer, last()));
  S.focus = S.token = S.pair = null;
  S.off.clear();
  for (const b of $('examples').children) b.setAttribute('aria-pressed', b.dataset.text === text);
  // A long text does not fit the input box, so also show it in full.
  $('storyText').hidden = text.length < 160;
  $('storyText').textContent = text.replace(/\n+/g, '\n');
  renderNext();
  renderFlow(wave);
  if (!S.writing) renderDetails();
}

function renderDetails() {
  renderTokens();
  renderAttention();
  renderDictionary();
  renderRebuild();
  renderSurgery();
}

function sample(p, u = Math.random()) {
  for (let i = 0; i < p.length; i++) if ((u -= p[i]) < 0) return i;
  return topIndices(p, 1)[0];
}

function addToken(id) {
  setText($('text').value + tok.decode([id]), true);
}

function renderNext() {
  const p = softmax(S.logits, S.temperature), top = topIndices(p, 9);
  draw('nextBars', top.map(id => `<button class="word" data-key="${id}" data-id="${id}" aria-label="Add ${esc(tokenText(id))}, ${pct(p[id])}">
    ${tokenHTML(id)}<span><i style="width:${100 * p[id] / p[top[0]]}%"></i></span><span>${pct(p[id])}</span></button>`).join(''));
}

async function writeStory() {
  if (S.writing) { S.writing = false; return; }
  S.writing = true;
  $('story').textContent = 'Stop';
  $('next').disabled = $('text').disabled = true;
  for (let n = 0; n < 120 && S.writing && S.ids.length < model.maxTokens; n++) {
    const id = sample(softmax(S.logits, S.temperature));
    if (id === tok.eos) break;
    setText($('text').value + tok.decode([id]));
    $('text').scrollTop = 1e6;
    await new Promise(done => setTimeout(done, 60));
  }
  S.writing = false;
  $('story').textContent = 'Write a story';
  $('next').disabled = $('text').disabled = false;
  renderDetails();
}

// ---------- the machine diagram ----------

function renderFlow(wave) {
  const T = S.ids.length, hidden = Math.max(0, T - FLOW_ROWS), focus = S.focus ?? last();
  const shown = S.ids.map((_, t) => t).slice(hidden);
  const box = $('flow'), W = Math.max(660, box.parentElement.clientWidth);
  const left = 112, size = 28, step = (W - left - size - 8) / model.layers, rowH = 40, top = 58 + (hidden ? rowH : 0);
  const x = l => left + l * step, y = t => top + (t - hidden) * rowH + rowH / 2;
  const H = top + shown.length * rowH + 62;
  const names = ['Embedding', ...Array(model.layers).fill('')];
  let html = names.map((n, l) => l
    ? `<button class="col" data-key="b${l}" data-block="${l}" style="left:${x(l) + size / 2}px;top:20px" data-tip="Open block ${l} below">${l}</button>`
    : `<span class="colName" style="left:${x(0) + size / 2}px;top:28px">${n}</span>`).join('')
    + `<span class="colName" style="left:${(x(1) + x(8) + size) / 2}px;top:0">Eight blocks, each updating the 64 numbers of every token</span>`;
  if (hidden) html += `<span class="earlier" style="top:62px">${hidden} earlier</span>`;
  html += shown.map(t => `<button class="row" data-key="t${t}" data-token="${t}" aria-pressed="${t === focus}" aria-label="Show what ${esc(tokenText(S.ids[t]))} looks at" style="top:${y(t) - 16}px">${tokenHTML(S.ids[t])}</button>`).join('');

  let links = '';
  for (const t of shown) links += `<path d="M${x(0) + size},${y(t)}H${x(8)}" stroke="#dcdcec" stroke-width="1.5"/>`;
  for (let l = 0; l < model.layers; l++) {
    const w = meanAttention(l, focus);
    const flows = shown.filter(t => t <= focus).map(t => [y(t), w[t]]);
    if (hidden) flows.push([78, w.slice(0, hidden).reduce((a, b) => a + b, 0)]);
    for (const [from, weight] of flows) if (weight > .02) {
      const a = x(l) + size, b = x(l + 1), m = (a + b) / 2;
      links += `<path class="link" style="--c:${l + .5}" d="M${a},${from}C${m},${from} ${m},${y(focus)} ${b},${y(focus)}" fill="none" stroke="var(--attn)" stroke-width="${1 + 8 * weight}" stroke-opacity="${.18 + .7 * weight}"/>`;
    }
  }
  const layer = S.sae.layer, lx = x(layer) + size / 2, ly = y(last());
  links += `<rect x="${x(layer) - 5}" y="${ly - 19}" width="38" height="38" rx="7" fill="none" stroke="#e0a100" stroke-width="4"/><path d="M${lx},${ly + 20}V${H - 38}" stroke="#e0a100" stroke-width="4"/>`;
  const active = S.z.filter(Boolean).length;
  html = `<svg aria-hidden="true">${links}</svg>${html}<button class="lens" data-key="lens" data-lens="1" style="left:${lx}px;top:${H - 40}px">Microscope: ${active} active features</button>`;
  draw('flow', html);
  box.style.height = H + 'px';
  box.classList.toggle('wave', wave);
  for (let l = 0; l <= model.layers; l++) {
    const max = peak(S.run.states[l].subarray(hidden * model.d));
    for (const t of shown) {
      const c = document.createElement('canvas');
      paint(c, stateAt(S.run, l, t), 8, v => signed(v, max));
      c.style.cssText += `;left:${x(l)}px;top:${y(t) - 14}px;--c:${l}`;
      c.dataset.tip = `“${tokenText(S.ids[t])}” ${l ? 'after block ' + l : 'before any block'}${l === model.layers ? ' and a final rescale' : ''}: 64 numbers`;
      box.append(c);
    }
  }
  $('flowCaption').innerHTML = `Each small square holds 64 numbers. Blue is positive, red is negative. Violet lines show how much ${tokenHTML(S.ids[focus])} takes from each earlier token, averaged over 16 heads. Select another token to follow it.`;
}

function meanAttention(l, t) {
  const T = S.ids.length, w = S.run.attention[l].weights, out = new Array(T).fill(0);
  for (let n = 0; n < model.heads; n++) for (let s = 0; s <= t; s++) out[s] += w[(n * T + t) * T + s] / model.heads;
  return out;
}

// ---------- tokens ----------

function renderTokens() {
  const T = S.ids.length, first = Math.max(0, T - 40), pick = S.token ?? Math.max(0, T - 2);
  draw('chips', S.ids.slice(first).map((id, i) => `<button data-key="${first + i}" data-token="${first + i}" aria-pressed="${first + i === pick}">${tokenHTML(id)}<small>${id}</small></button>`).join(''));
  const id = S.ids[pick], E = model.w['wte.weight'], d = model.d, own = E.subarray(id * d, (id + 1) * d);
  const similarity = new Float32Array(E.length / d);
  for (let v = 0; v < similarity.length; v++) {
    let dot = 0, norm = 0;
    for (let i = 0; i < d; i++) { const e = E[v * d + i]; dot += e * own[i]; norm += e * e; }
    similarity[v] = v === id ? -1 : dot / Math.sqrt(norm);
  }
  const length = Math.hypot(...own), near = topIndices(similarity, 12);
  $('neighbours').innerHTML = `<h3>Closest to ${tokenHTML(id)}</h3><div class="near">${near.map(v => `<div>${tokenHTML(v)}<i style="width:${100 * Math.max(0, similarity[v] / length)}%"></i><span>${(similarity[v] / length).toFixed(2)}</span></div>`).join('')}</div>`;
}

// ---------- attention ----------

function renderAttention() {
  const T = S.ids.length, first = Math.max(0, T - MATRIX_ROWS), n = T - first, { weights, q, k } = S.run.attention[S.block - 1];
  const at = (h, t, s) => weights[(h * T + t) * T + s];
  draw('blocks', '<b>Block</b>' + Array.from({ length: model.layers }, (_, i) => `<button data-key="${i}" data-block="${i + 1}" aria-pressed="${i + 1 === S.block}">${i + 1}</button>`).join(''));
  const [to, from] = S.pair ??= [last(), Math.max(0, last() - 1)];
  $('hardest').innerHTML = `Find the head where ${tokenHTML(S.ids[to])} looks hardest at ${tokenHTML(S.ids[from])}`;

  const heads = draw('heads', Array.from({ length: model.heads }, (_, h) => `<button data-key="${h}" data-head="${h}" aria-pressed="${h === S.head}" aria-label="Head ${h + 1}"><canvas></canvas>${h + 1}</button>`).join(''));
  [...heads.querySelectorAll('canvas')].forEach((c, h) => {
    const values = [];
    for (let t = first; t < T; t++) for (let s = first; s < T; s++) values.push(s > t ? -1 : at(h, t, s));
    paint(c, values, n, w => w < 0 ? [240, 240, 248] : violet(.05 + .95 * w));
  });

  $('matrixTitle').textContent = `Block ${S.block}, head ${S.head + 1}${first ? `, last ${n} tokens` : ''}`;
  let cells = '<span></span>';
  for (let s = first; s < T; s++) cells += `<span class="lab up">${tokenHTML(S.ids[s])}</span>`;
  for (let t = first; t < T; t++) {
    cells += `<span class="lab side">${tokenHTML(S.ids[t])}</span>`;
    for (let s = first; s < T; s++) {
      if (s > t) { cells += '<span></span>'; continue; }
      const w = at(S.head, t, s);
      cells += `<button data-key="${t},${s}" data-to="${t}" data-from="${s}" class="${t === to && s === from ? 'pick' : ''}" style="background:rgb(${violet(.05 + .95 * w)});color:${w > .45 ? '#fff' : 'var(--ink)'}" data-tip="“${esc(tokenText(S.ids[t]))}” takes ${pct(w)} from “${esc(tokenText(S.ids[s]))}”" aria-label="${esc(tokenText(S.ids[t]))} takes ${pct(w)} from ${esc(tokenText(S.ids[s]))}">${w >= .1 ? Math.round(100 * w) : ''}</button>`;
    }
  }
  draw('matrix', cells).style.gridTemplateColumns = `auto repeat(${n},34px)`;

  const size = model.d / model.heads, rows = Array.from({ length: size }, (_, i) => {
    const a = q[to * model.d + S.head * size + i], b = k[from * model.d + S.head * size + i];
    return [a, b, a * b];
  });
  const scoreOf = s => { let sum = 0; for (let i = S.head * size; i < (S.head + 1) * size; i++) sum += q[to * model.d + i] * k[s * model.d + i]; return sum; };
  const rivals = S.ids.map((_, s) => s).slice(first, to + 1), f = v => v.toFixed(2).replace('-', '−');
  $('sum').innerHTML = `<h3>${tokenHTML(S.ids[to])} looking at ${tokenHTML(S.ids[from])}</h3>
    <p>${tokenHTML(S.ids[to])} asks a question (query). ${tokenHTML(S.ids[from])} offers a label (key). Matching signs raise the score.</p>
    <table><tr><th></th><th>Query</th><th>Key</th><th>Product</th></tr>${rows.map((r, i) => `<tr><th>Number ${i + 1}</th>${r.map(v => `<td>${f(v)}</td>`).join('')}</tr>`).join('')}<tr><th>Score</th><td></td><td></td><td>${f(scoreOf(from))}</td></tr></table>
    <p>Only the gap to rival scores counts. Softmax turns the scores into shares that add up to 100%, and the highest score takes the most.</p>
    <table class="rivals"><tr><th>Token</th><th>Score</th><th>Share</th></tr>${rivals.map(s => `<tr class="${s === from ? 'pick' : ''}"><th>${tokenHTML(S.ids[s])}</th><td>${f(scoreOf(s))}</td><td>${pct(at(S.head, to, s))}</td></tr>`).join('')}</table>
    ${first ? `<p class="hint">${first} earlier tokens also compete but are not listed.</p>` : ''}`;
}

function findHardest() {
  const T = S.ids.length, [to, from] = S.pair;
  let best = -1;
  S.run.attention.forEach(({ weights }, l) => {
    for (let h = 0; h < model.heads; h++) {
      const w = weights[(h * T + to) * T + from];
      if (w > best) { best = w; S.block = l + 1; S.head = h; }
    }
  });
}

// ---------- sparse autoencoder ----------

const featureName = f => {
  const i = S.sae.focus.indexOf(f);
  return `#${f}` + (i < 0 ? '' : ` (candidate for ${Object.keys(manifest.groups)[i].toLowerCase()})`);
};
const activeFeatures = () => [...S.z.keys()].filter(f => S.z[f] > 0).sort((a, b) => S.z[b] - S.z[a]);

function selectFeature(f) {
  S.feature = f;
  S.strength = 0;
  renderDictionary();
  renderRebuild();
  renderMeaning();
  renderSurgery();
}

function renderDictionary() {
  const x = stateAt(S.run, S.sae.layer, last()), r2 = explained(S.sae, x), n = activeFeatures().length;
  const familiar = tokenText(S.ids[last()]) === 'was';
  $('saeStatus').innerHTML = `On this sentence, <b>${n} of 128</b> features are active and explain <b>${pct(Math.max(0, r2), 0)}</b> of what makes the state different from average.`
    + (familiar ? '' : ' This SAE only studied sentences ending in “was”, so be sceptical here.')
    + (S.sae === original ? '' : ' You are using the SAE you trained.');
  draw('dictionary', Array.from(S.z, (v, f) => `<button data-key="${f}" data-feature="${f}" class="${v ? 'on' : ''} ${f === S.feature ? 'pick' : ''}" aria-pressed="${f === S.feature}" aria-label="Feature ${f}, strength ${v.toFixed(2)}" data-tip="Feature ${featureName(f)}: ${v ? 'strength ' + v.toFixed(2) : 'silent'}">${v || f === S.feature ? f : ''}</button>`).join(''));
}

function renderRebuild() {
  const x = Float32Array.from(stateAt(S.run, S.sae.layer, last()), (v, i) => v - S.sae.center[i]);
  const features = activeFeatures(), writes = features.map(f => S.sae.write(f, S.z[f]));
  const rebuilt = x.map((_, i) => features.reduce((sum, f, j) => sum + (S.off.has(f) ? 0 : writes[j][i]), 0));
  const missed = x.map((v, i) => v - rebuilt[i]), max = Math.max(peak(x), ...writes.map(peak));
  const energy = a => a.reduce((s, v) => s + v * v, 0);
  const parts = [
    ['<span>Model state</span>', x, 'total'],
    ...features.map((f, j) => [`<label><input type="checkbox" data-key="${f}" value="${f}" ${S.off.has(f) ? '' : 'checked'}>Feature #${f}</label>`, writes[j], '', S.off.has(f)]),
    [`<span>Rebuilt, ${pct(Math.max(0, 1 - energy(missed) / energy(x)), 0)} explained</span>`, rebuilt, 'total'],
    ['<span>Still missing</span>', missed, ''],
  ];
  const box = draw('rebuild', parts.map(([label, , cls, off]) => `<div class="part ${cls}" ${off ? 'style="opacity:.35"' : ''}>${label}<canvas></canvas><output></output></div>`).join('')
    + '<div class="scale"><span><i style="background:#1668d0"></i>pushes the number up</span><span><i style="background:#d0421f"></i>pushes it down</span><span>Shown as the difference from the average state</span></div>');
  const canvases = [...box.querySelectorAll('canvas')], outs = [...box.querySelectorAll('output')];
  canvases.forEach((c, i) => paint(c, parts[i][1], 64, (v, at) => signed(v, max)));
  const read = at => outs.forEach((o, i) => o.textContent = at < 0 ? '' : parts[i][1][at].toFixed(3).replace('-', '−'));
  canvases.forEach(c => {
    c.onpointermove = e => {
      const b = c.getBoundingClientRect(), at = Math.max(0, Math.min(63, Math.floor((e.clientX - b.left) / b.width * 64)));
      read(at);
      canvases.forEach((other, i) => paint(other, parts[i][1], 64, (v, j) => j === at ? signed(v, max) : signed(v, max).map(ch => 255 - (255 - ch) * .45)));
      showTip(`Number ${at + 1} of 64`, e.clientX, e.clientY);
      e.stopPropagation();
    };
    c.onpointerleave = () => { read(-1); tip.hidden = true; canvases.forEach((other, i) => paint(other, parts[i][1], 64, v => signed(v, max))); };
  });
}

// ---------- what a feature means ----------

const stateCache = new Map();
function wasState(opening, word) {
  const text = `${opening} ${word} was`;
  if (!stateCache.has(text)) {
    const run = model.forward(tok.encode(text), { stopAfter: original.layer });
    stateCache.set(text, run.states[original.layer].slice(-model.d));
  }
  return stateCache.get(text);
}

const EXPERIMENTS = [
  { name: 'Try four kinds of nouns', others: false, opening: 'Mia saw that the' },
  { name: 'Add people and creatures', others: true, opening: 'Mia saw that the' },
  { name: 'Change only the opening', others: true, opening: 'Suddenly the' },
];

function renderMeaning() {
  const f = S.feature, choices = [...new Set([...S.sae.focus, f])];
  draw('experiments', EXPERIMENTS.map((e, i) => `<button data-key="${i}" data-i="${i}" aria-pressed="${e.others === S.others && e.opening === S.opening}">${i + 1}. ${e.name}</button>`).join(''));
  $('meaningFeature').innerHTML = choices.map(c => `<option value="${c}" ${c === f ? 'selected' : ''}>${featureName(c)}</option>`).join('');
  const option = o => `<option ${o === S.opening ? 'selected' : ''}>${o}</option>`;
  $('opening').innerHTML = `<optgroup label="Seen while training the SAE">${manifest.trainOpenings.map(option).join('')}</optgroup><optgroup label="New to the SAE">${manifest.testOpenings.map(option).join('')}</optgroup>`;
  const groups = { ...manifest.groups };
  if (S.others) groups.Others = OTHERS;
  if (S.words.length) groups['Your words'] = S.words;
  const strength = {};
  for (const words of Object.values(groups)) for (const w of words) strength[w] = S.sae.encode(wasState(S.opening, w))[f];
  const max = Math.max(1, ...Object.values(strength));
  draw('nouns', Object.entries(groups).map(([g, words]) => `<div class="group"><b>${g}</b><div>${words.map(w => {
    const v = strength[w], a = v ? .15 + .85 * v / max : 0;
    return `<button class="noun" data-key="${esc(g + w)}" data-word="${esc(w)}" style="background:rgb(${mix([255, 178, 0], a)})" data-tip="${v ? 'Strength ' + v.toFixed(2) : 'Silent'}. Select to load this sentence." aria-label="${esc(w)}, strength ${v.toFixed(2)}">${esc(w)}</button>`;
  }).join('')}</div></div>`).join(''));

  const lit = Object.entries(groups).map(([g, words]) => [g, words.filter(w => strength[w] > 0).length, words.length]).filter(g => g[1]);
  const strongest = Object.keys(strength).reduce((a, b) => strength[b] > strength[a] ? b : a);
  $('verdict').innerHTML = `After “${esc(S.opening)}…”, feature #${f} ` + (lit.length
    ? `responds to ${lit.map(([g, n, of]) => `<b>${n} of ${of}</b> in ${g.toLowerCase()}`).join(', ')}. The strongest response is <b>${esc(strongest)}</b> at ${strength[strongest].toFixed(1)}. ${S.others || S.words.length ? 'Does your label still fit?' : 'What would you name it? Now try to prove yourself wrong.'}`
    : 'stays silent for every word here. The same nouns, a different opening, and the clue is gone. A feature depends on the whole sentence.');
}

// ---------- editing a feature ----------

const currentEdit = () => ({ layer: S.sae.layer, position: last(), delta: S.sae.write(S.feature, S.strength - S.z[S.feature]) });

function renderSurgery() {
  const f = S.feature, natural = S.z[f];
  const choices = [...new Set([S.sae.focus[0], ...activeFeatures(), f])];
  draw('surgeryFeatures', choices.map(c => `<button data-key="${c}" data-feature="${c}" aria-pressed="${c === f}">${featureName(c)}${S.z[c] ? '' : ', silent'}</button>`).join(''));
  $('strength').value = S.strength;
  $('strength').max = Math.max(8, Math.ceil(natural));
  $('strengthLabel').innerHTML = `Strength of #${f}: <output>${S.strength.toFixed(2)}</output>`;
  $('natural').textContent = `natural: ${natural.toFixed(2)}`;
  const share = natural / $('strength').max;
  $('natural').style.left = `calc(${100 * share}% + ${8 - 16 * share}px)`;

  const before = softmax(S.logits), after = S.strength === natural ? before : softmax(model.logits(model.forward(S.ids, { edit: currentEdit() })));
  const change = before.map((p, i) => Math.abs(after[i] - p)), same = after === before || peak(change) < 5e-5;
  const rows = topIndices(same ? before : change, 7).sort((a, b) => before[b] - before[a]);
  const max = Math.max(...rows.map(i => Math.max(before[i], after[i])));
  $('edited').innerHTML = rows.map(i => `<div class="pair">${tokenHTML(i)}<span class="pairBar"><i style="width:${100 * before[i] / max}%"></i><i style="width:${100 * after[i] / max}%"></i></span><span>${pct(before[i])} → <b>${pct(after[i])}</b></span></div>`).join('');
  const biggest = topIndices(change, 1)[0];
  $('editNote').innerHTML = same
    ? natural ? 'The feature is at its natural strength, so nothing changes.' : `Feature #${f} is silent in this sentence, so there is nothing to remove and the prediction stays the same. Drag right to force it on.`
    : `${S.strength < natural ? S.strength ? 'Weakening' : 'Removing' : natural ? 'Boosting' : 'Forcing on'} feature #${f} moves ${tokenHTML(biggest)} from ${pct(before[biggest])} to <b>${pct(after[biggest])}</b>, the largest change of any token.`;
  $('both').innerHTML = '';
}

async function continueBoth() {
  const button = $('continueBoth'), start = S.ids.slice(), edit = currentEdit(), dice = Array.from({ length: 40 }, Math.random);
  const paths = [{ ids: start.slice() }, { ids: start.slice(), edit }];
  button.disabled = true;
  $('both').innerHTML = ['Original', 'After edit'].map(n => `<div><h3><i></i>${n}</h3><p></p></div>`).join('');
  const boxes = $('both').querySelectorAll('p');
  for (const u of dice) {
    if (!boxes[0].isConnected) break;   // the sentence or the edit changed meanwhile
    paths.forEach((path, i) => {
      if (path.done || path.ids.length >= model.maxTokens) return;
      const id = sample(softmax(model.logits(model.forward(path.ids, { edit: path.edit })), .7), u);
      if (id === tok.eos) { path.done = true; return; }
      path.ids.push(id);
      boxes[i].innerHTML = `<span class="given">${esc(tok.decode(start))}</span><mark>${esc(tok.decode(path.ids.slice(start.length)))}</mark>`;
    });
    await frame();
  }
  button.disabled = false;
}

// ---------- training ----------

const runs = [];
let data;
async function trainingData(report) {
  const collect = async (openings, from, to) => {
    const X = [], labels = [];
    for (const [c, nouns] of Object.values(manifest.groups).entries()) for (const w of nouns.slice(from, to)) {
      for (const o of openings) { X.push(...wasState(o, w)); labels.push(c); }
      report(labels.length);
      await frame();
    }
    return { X: Float32Array.from(X), labels };
  };
  return { train: await collect(manifest.trainOpenings, 0, manifest.trainNouns), test: await collect(manifest.testOpenings, manifest.trainNouns) };
}

async function train() {
  const k = +$('k').value, status = $('trainStatus');
  $('trainGo').disabled = $('k').disabled = true;
  data ??= await trainingData(n => status.textContent = `Running the model on training sentences: ${n}`);
  const trainer = new Trainer(data.train.X, model.d, { k, layer: original.layer }), run = { k, loss: [], sae: trainer.sae };
  runs.push(run);
  while (trainer.steps < 1000) {
    const end = performance.now() + 14;
    let sum = 0, n = 0;
    while (performance.now() < end && trainer.steps < 1000) { sum += trainer.step(); n++; }
    run.loss.push([trainer.steps, sum / n]);
    status.textContent = `Step ${trainer.steps} of 1,000`;
    renderCurve();
    await frame();
  }
  run.seen = explained(run.sae, data.train.X);
  run.unseen = explained(run.sae, data.test.X);
  const z = Array.from({ length: data.train.labels.length }, (_, r) => run.sae.encode(data.train.X.subarray(r * model.d, (r + 1) * model.d)));
  run.sae.focus = Object.keys(manifest.groups).map((_, c) => {
    const member = data.train.labels.map(l => l === c), scores = run.sae.bias.map((_, f) => auc(z.map(row => row[f]), member));
    return topIndices(scores, 1)[0];
  });
  status.textContent = 'Done. Try a different limit and compare.';
  $('trainGo').disabled = $('k').disabled = false;
  renderRuns();
}

function renderCurve() {
  const W = $('curve').clientWidth, H = 240, L = 48, B = 30, R = 70, shown = runs.slice(-4);
  const x = s => L + (W - L - R) * s / 1000, y = v => 10 + (H - B - 10) * Math.log(1.5 / Math.max(v, .003)) / Math.log(1.5 / .003);
  const grid = [1, .1, .01].map(v => `<path d="M${L},${y(v)}H${W - R}" stroke="#d9d9ea"/><text x="${L - 8}" y="${y(v) + 5}" text-anchor="end">${v}</text>`).join('');
  const lines = shown.map((r, i) => {
    const now = i === shown.length - 1, end = r.loss.at(-1);
    return `<path d="M${r.loss.map(([s, v]) => `${x(s).toFixed(1)},${y(v).toFixed(1)}`).join('L')}" fill="none" stroke="${now ? 'var(--attn)' : '#a9a8c8'}" stroke-width="2" stroke-linejoin="round"/>`
      + (now ? `<circle cx="${x(end[0])}" cy="${y(end[1])}" r="5" fill="var(--attn)"/><text x="${x(end[0]) + 10}" y="${y(end[1]) + 5}" style="fill:var(--ink);font-weight:700">${end[1].toFixed(3)}</text>` : '');
  }).join('');
  $('curve').innerHTML = `<h3>Rebuilding error while training (lower is better)</h3><svg role="img" aria-label="Training loss, now ${shown.at(-1).loss.at(-1)[1].toFixed(3)}">${grid}${lines}<text x="${L}" y="${H - 4}">Step 0</text><text x="${W - R}" y="${H - 4}" text-anchor="end">1,000</text></svg>`
    + (shown.length > 1 ? '<p class="hint">Violet is the latest run. Grey lines are your earlier runs.</p>' : '');
}

function renderRuns() {
  const row = (name, r, i) => `<tr><td>${name}</td><td>${r.sae.k}</td><td>${pct(r.seen, 0)}</td><td>${pct(r.unseen, 0)}</td><td>#${r.sae.focus[0]}</td><td><button data-key="${i}" data-run="${i}" aria-pressed="${S.sae === r.sae}">${S.sae === r.sae ? 'In use' : 'Use it above'}</button></td></tr>`;
  const base = { sae: original, seen: explained(original, data.train.X), unseen: explained(original, data.test.X) };
  draw('runs', `<table><tr><th>Run</th><th>Features at once</th><th>Explained, training sentences</th><th>Explained, new sentences</th><th>Animal candidate</th><th></th></tr>${row('From the notebook', base, -1)}${runs.filter(r => r.unseen !== undefined).map((r, i) => row(`Yours ${i + 1}`, r, i)).join('')}</table>
    <p class="hint" style="margin-top:14px">The animal candidate gets a new number each time. Feature numbers are arbitrary slots, so a number from one run says nothing about another. The score on new sentences also shifts between runs, because each run starts from random weights.</p>`);
}

// ---------- wiring ----------

function wire() {
  $('examples').innerHTML = EXAMPLES.map(t => `<button data-text="${t}">${t.replace(/(fox|pie|boy|Suddenly)/, '<b>$1</b>')}</button>`).join('');
  onClick('examples', ({ text }) => { S.writing = false; setText(text, true); });
  let queued;
  $('text').addEventListener('input', () => { cancelAnimationFrame(queued); queued = requestAnimationFrame(() => update()); });
  $('text').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); $('next').click(); } });
  const addNext = () => {
    const p = softmax(S.logits, S.temperature);
    p[tok.eos] = 0;   // "end of story" has no visible text to add
    addToken(sample(p, Math.random() * p.reduce((a, b) => a + b, 0)));
  };
  $('next').onclick = addNext;
  $('story').onclick = writeStory;
  $('temp').oninput = e => { S.temperature = +e.target.value; $('tempOut').textContent = S.temperature.toFixed(1); renderNext(); };
  onClick('nextBars', ({ id }) => { if (+id !== tok.eos) addToken(+id); });
  onClick('flow', d => {
    if (d.token) { S.focus = +d.token; renderFlow(false); }
    if (d.block) { S.block = +d.block; renderAttention(); $('attention').scrollIntoView(); }
    if (d.lens) $('microscope').scrollIntoView();
  });
  onClick('chips', d => { S.token = +d.token; renderTokens(); });
  onClick('blocks', d => { S.block = +d.block; renderAttention(); });
  onClick('heads', d => { S.head = +d.head; renderAttention(); });
  onClick('matrix', d => { S.pair = [+d.to, +d.from]; renderAttention(); });
  $('hardest').onclick = () => { findHardest(); renderAttention(); };
  onClick('dictionary', d => selectFeature(+d.feature));
  $('rebuild').addEventListener('change', e => { const f = +e.target.value; e.target.checked ? S.off.delete(f) : S.off.add(f); renderRebuild(); });
  onClick('experiments', d => { Object.assign(S, { others: EXPERIMENTS[d.i].others, opening: EXPERIMENTS[d.i].opening }); renderMeaning(); });
  $('meaningFeature').onchange = e => selectFeature(+e.target.value);
  $('opening').onchange = e => { S.opening = e.target.value; renderMeaning(); };
  $('addWord').onsubmit = e => {
    e.preventDefault();
    const w = $('word').value.trim();
    if (w && !S.words.includes(w)) S.words.push(w);
    $('word').value = '';
    renderMeaning();
  };
  onClick('nouns', d => setText(`${S.opening} ${d.word} was`, true));
  onClick('surgeryFeatures', d => selectFeature(+d.feature));
  $('strength').oninput = e => { S.strength = +e.target.value; renderSurgery(); };
  $('undo').onclick = () => { S.strength = S.z[S.feature]; renderSurgery(); };
  $('continueBoth').onclick = continueBoth;
  $('k').oninput = e => $('kOut').textContent = e.target.value;
  $('trainGo').onclick = train;
  onClick('runs', d => {
    const done = runs.filter(r => r.unseen !== undefined);
    S.sae = +d.run < 0 ? original : done[d.run].sae;
    S.feature = S.sae.focus[0];
    S.strength = 0;
    update();
    renderMeaning();
    renderRuns();
  });
  let width = innerWidth;
  addEventListener('resize', () => { if (innerWidth !== width) { width = innerWidth; renderFlow(false); if (runs.length) renderCurve(); } });
}

async function load() {
  const get = async path => { const r = await fetch(path); if (!r.ok) throw new Error(`${path}: ${r.status}`); return r; };
  const [m, merges, response] = await Promise.all([get('data/manifest.json').then(r => r.json()), get('data/merges.txt').then(r => r.text()), get('data/weights.bin')]);
  manifest = m;
  const total = +response.headers.get('content-length'), reader = response.body.getReader(), chunks = [];
  for (let size = 0; ;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    $('loadText').textContent = `Loading the model: ${(size / 1e6).toFixed(1)} MB of ${(total / 1e6).toFixed(1)} MB`;
    $('loadBar').style.width = 100 * size / total + '%';
  }
  ({ tok, model, sae: original } = build(m, await new Blob(chunks).arrayBuffer(), merges));
  S.sae = original;
  S.feature = original.focus[0];
}

try {
  await load();
  $('loading').hidden = true;
  $('machine').hidden = false;
  for (const id of ['text', 'next', 'story']) $(id).disabled = false;
  wire();
  setText(EXAMPLES[0], true);
  findHardest();
  renderAttention();
  await frame();
  renderMeaning();
} catch (error) {
  console.error(error);
  $('loadText').textContent = location.protocol === 'file:'
    ? 'This page needs a web server. In the docs folder run “python3 -m http.server”, then open localhost:8000.'
    : 'The model did not load. Check your connection and reload the page.';
}
