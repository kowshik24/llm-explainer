import { build, softmax, topIndices, Trainer, explained, auc } from './engine.js';
import { $, esc, pct, num, peak, frame, S, tok, model, original, manifest, setModel, last, stateAt, tokenHTML, tokenText, signed, violet, mix, paint, showTip, hideTip, draw, onClick } from './shared.js';
import { renderFlow, renderStage, renderGuesses, openStage, stepCount, findHardest, renderScope, wireLayers } from './layers.js';

const EXAMPLES = ['Mia saw that the fox was', 'Mia saw that the pie was', 'Mia saw that the boy was', 'Suddenly the fox was', 'Once upon a time, there was a little'];
const OTHERS = ['boy', 'girl', 'man', 'king', 'dragon', 'robot', 'toy', 'tree'];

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
  S.focus = S.pair = S.guesses = S.effects = null;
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
  renderGuesses();
  renderStage();
  renderBroken();
  renderDictionary();
  renderScope();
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
  S.guesses = null;
  if (S.stage !== null) openStage(null);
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
  renderScope();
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
  const box = draw('rebuild', parts.map(([label, , cls, off]) => `<div class="line ${cls}" ${off ? 'style="opacity:.35"' : ''}>${label}<canvas></canvas><output></output></div>`).join('')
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
    c.onpointerleave = () => { read(-1); hideTip(); canvases.forEach((other, i) => paint(other, parts[i][1], 64, v => signed(v, max))); };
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

// ---------- comparing two predictions ----------

function compare(box, before, after) {
  const change = before.map((p, i) => Math.abs(after[i] - p)), same = after === before || peak(change) < 5e-5;
  const rows = topIndices(same ? before : change, 7).sort((a, b) => before[b] - before[a]);
  const max = Math.max(...rows.map(i => Math.max(before[i], after[i])));
  $(box).innerHTML = rows.map(i => `<div class="pair">${tokenHTML(i)}<span class="pairBar"><i style="width:${100 * before[i] / max}%"></i><i style="width:${100 * after[i] / max}%"></i></span><span>${pct(before[i])} → <b>${pct(after[i])}</b></span></div>`).join('');
  return { same, biggest: topIndices(change, 1)[0] };
}

// Tells the story twice, once intact and once with the given change, using the same dice rolls.
async function continueStories(button, box, label, change) {
  const start = S.ids.slice(), dice = Array.from({ length: 40 }, Math.random);
  const paths = [{ ids: start.slice() }, { ids: start.slice(), change }];
  button.disabled = true;
  box.innerHTML = ['Original', label].map(n => `<div><h3><i></i>${n}</h3><p></p></div>`).join('');
  const boxes = box.querySelectorAll('p');
  for (const u of dice) {
    if (!boxes[0].isConnected) break;   // the sentence or the change is no longer the same
    paths.forEach((path, i) => {
      if (path.done || path.ids.length >= model.maxTokens) return;
      const id = sample(softmax(model.logits(model.forward(path.ids, path.change)), .7), u);
      if (id === tok.eos) { path.done = true; return; }
      path.ids.push(id);
      boxes[i].innerHTML = `<span class="given">${esc(tok.decode(start))}</span><mark>${esc(tok.decode(path.ids.slice(start.length)))}</mark>`;
    });
    await frame();
  }
  button.disabled = false;
}

// ---------- switching parts off ----------

const headsOf = l => Array.from({ length: model.heads }, (_, n) => `${l}.${n}`);
const blocks = () => Array.from({ length: model.layers }, (_, l) => l);
const allParts = () => blocks().flatMap(l => [...headsOf(l), l + '.think']);
const partName = key => { const [l, n] = key.split('.'); return `Block ${+l + 1}, ${n === 'think' ? 'thinking' : 'head ' + (+n + 1)}`; };
const isBroken = keys => keys.every(k => S.broken.has(k));
const BREAKS = {
  'Block 1 stops thinking': () => ['0.think'],
  'Block 2 loses its heads': () => headsOf(1),
  'No attention anywhere': () => blocks().flatMap(headsOf),
  'No thinking anywhere': () => blocks().map(l => l + '.think'),
};
const predict = broken => softmax(model.logits(model.forward(S.ids, { broken: new Set(broken) })));

function partLook(key) {
  if (S.broken.has(key)) return { text: 'off', style: '', tip: partName(key) + ' is switched off' };
  const move = S.effects?.get(key);
  if (move === undefined) return { text: '', style: '', tip: partName(key) + ' is working' };
  const shade = move ** .7;
  return { text: Math.round(100 * move), style: `background:rgb(${violet(shade)});${shade > .68 ? 'color:#fff' : ''}`, tip: `${partName(key)}: switching off only this moves ${pct(move, 0)} of the chance` };
}

function renderBroken() {
  draw('breaks', Object.entries(BREAKS).map(([name, keys]) => `<button data-key="${name}" data-name="${name}" aria-pressed="${isBroken(keys()) && keys().length === S.broken.size}">${name}</button>`).join('')
    + `<button data-key="repair" data-repair="1" ${S.broken.size ? '' : 'disabled'}>Repair everything</button>`);
  const part = key => { const { text, style, tip } = partLook(key); return `<button role="switch" data-key="${key}" data-part="${key}" aria-checked="${!S.broken.has(key)}" aria-label="${partName(key)}" data-tip="${tip}" style="${style}">${text}</button>`; };
  draw('parts', `<span></span>${headsOf(0).map((_, n) => `<span>${n + 1}</span>`).join('')}<span></span><span>Thinking</span>`
    + blocks().map(l => `<b>Block ${l + 1}</b>${headsOf(l).map(part).join('')}<button class="all" role="switch" data-key="all${l}" data-all="${l}" aria-checked="${!isBroken(headsOf(l))}" aria-label="All heads of block ${l + 1}">All</button>${part(l + '.think')}`).join(''));
  const before = softmax(S.logits), after = S.broken.size ? predict(S.broken) : before;
  compare('brokenBars', before, after);
  const [was, now] = [before, after].map(p => topIndices(p, 1)[0]);
  $('brokenNote').innerHTML = !S.broken.size ? 'Everything is working. Switch any square off to see what it was doing.'
    : `<b>${pct(moved(before, after), 0)}</b> of the chance moved to other words. `
    + (was === now ? `The favourite is still ${tokenHTML(was)}, at ${pct(after[now])} instead of ${pct(before[was])}.` : `The favourite was ${tokenHTML(was)} and is now ${tokenHTML(now)}, at ${pct(after[now])}.`)
    + (now === S.ids[last()] && now !== was ? ' The model is repeating your last word.' : '');
  $('brokenBoth').innerHTML = '';
  $('continueBroken').disabled = !S.broken.size;
  renderEffects();
}

const moved = (before, after) => before.reduce((sum, p, i) => sum + Math.abs(after[i] - p), 0) / 2;

// Switches off one part at a time and records how far the prediction moves.
async function findWhatMatters() {
  const run = S.run, before = softmax(S.logits), keys = allParts();
  S.effects = new Map();
  $('scan').disabled = true;
  renderBroken();
  for (const [i, key] of keys.entries()) {
    S.effects.set(key, moved(before, predict([key])));
    const button = $('parts').querySelector(`[data-part="${key}"]`), { text, style, tip } = partLook(key);
    button.textContent = text; button.style.cssText = style; button.dataset.tip = tip;
    $('effects').textContent = `Switching off part ${i + 1} of ${keys.length}, one at a time`;
    await frame();
    if (S.run !== run) break;   // a new sentence needs a new scan
  }
  $('scan').disabled = false;
  renderEffects();
}

function renderEffects() {
  if (S.effects?.size !== allParts().length) { if (!S.effects) $('effects').innerHTML = ''; return; }
  const T = S.ids.length, heads = blocks().flatMap(headsOf).map(key => {
    const [l, n] = key.split('.').map(Number), row = S.run.blocks[l].weights.subarray((n * T + last()) * T, (n * T + last()) * T + last());
    const at = row.length ? topIndices(row, 1)[0] : 0;
    return { key, move: S.effects.get(key), at, look: row[at] ?? 0 };
  });
  const best = heads.reduce((a, b) => b.move > a.move ? b : a), looker = heads.reduce((a, b) => b.look > a.look ? b : a);
  $('effects').innerHTML = `<p>Of the 128 heads, <b>${partName(best.key).toLowerCase()}</b> matters most here. Without it, ${pct(best.move, 0)} of the chance moves. <button class="small" data-look="${best.key}">See where it looks</button></p>`
    + (looker.look && looker.move < best.move / 2 ? `<p>Looking hard is not the same as mattering. From ${tokenHTML(S.ids[last()])}, <b>${partName(looker.key).toLowerCase()}</b> looks hardest, with ${pct(looker.look, 0)} on ${tokenHTML(S.ids[looker.at])}. Without it, only ${pct(looker.move, 0)} moves.</p>` : '');
}

function flip(keys) {
  const off = isBroken(keys);
  for (const k of keys) off ? S.broken.delete(k) : S.broken.add(k);
  renderBroken();
}

// ---------- links that reopen the page as it is now ----------

function makeLink() {
  const q = new URLSearchParams({ text: $('text').value });
  if (S.stage !== null) { q.set('layer', S.stage); q.set('step', S.step); q.set('head', S.head); }
  if (S.focus !== null) q.set('token', S.focus);
  if (S.broken.size) q.set('off', [...S.broken].join(' '));
  return '#' + q;
}

function openLink() {
  const q = new URLSearchParams(location.hash.slice(1));
  if (!q.has('text')) return false;
  const whole = (name, max) => Math.min(Math.max(Math.trunc(q.get(name)) || 0, 0), max);
  const off = (q.get('off') ?? '').split(' ');
  S.writing = false;
  S.broken = new Set(allParts().filter(k => off.includes(k)));
  setText(q.get('text'), true);
  findHardest(4);
  S.pair = null;
  if (q.has('head')) S.head = whole('head', model.heads - 1);
  if (q.has('token')) { S.focus = whole('token', last()); renderFlow(); renderGuesses(); }
  if (q.has('layer')) { const layer = whole('layer', model.layers + 1); openStage(layer, whole('step', stepCount(layer) - 1)); }
  else {
    if (S.stage !== null) openStage(null);
    if (S.broken.size) $('break').scrollIntoView();
  }
  return true;
}

async function copyLink() {
  history.replaceState(null, '', makeLink());
  const done = await navigator.clipboard.writeText(location.href).then(() => 'Copied', () => 'See address bar');
  $('share').textContent = done;
  setTimeout(() => $('share').textContent = 'Copy link', 2000);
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
  const { same, biggest } = compare('edited', before, after);
  $('editNote').innerHTML = same
    ? natural ? 'The feature is at its natural strength, so nothing changes.' : `Feature #${f} is silent in this sentence, so there is nothing to remove and the prediction stays the same. Drag right to force it on.`
    : `${S.strength < natural ? S.strength ? 'Weakening' : 'Removing' : natural ? 'Boosting' : 'Forcing on'} feature #${f} moves ${tokenHTML(biggest)} from ${pct(before[biggest])} to <b>${pct(after[biggest])}</b>, the largest change of any token.`;
  $('both').innerHTML = '';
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

async function renderAuc() {
  data ??= await trainingData(n => $('aucTable').textContent = `Running the model on sentence ${n}`);
  const score = ({ X, labels }, c, f) => auc(labels.map((_, r) => S.sae.encode(X.subarray(r * model.d, (r + 1) * model.d))[f]), labels.map(l => l === c));
  $('aucTable').innerHTML = `<table><tr><th>Group</th><th>Candidate</th><th>Training</th><th>New sentences</th></tr>${Object.keys(manifest.groups).map((g, c) => `<tr><th>${g}</th><td>#${S.sae.focus[c]}</td><td>${pct(score(data.train, c, S.sae.focus[c]), 0)}</td><td>${pct(score(data.test, c, S.sae.focus[c]), 0)}</td></tr>`).join('')}</table>`;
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
  $('temp').oninput = e => { S.temperature = +e.target.value; $('tempOut').textContent = S.temperature.toFixed(1); renderNext(); if (S.stage === model.layers + 1) renderStage(); };
  onClick('nextBars', ({ id }) => { if (+id !== tok.eos) addToken(+id); });
  wireLayers({ addToken, selectFeature, renderNext });
  $('aucBox').addEventListener('toggle', e => { if (e.target.open) renderAuc(); });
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
  $('continueBoth').onclick = () => continueStories($('continueBoth'), $('both'), 'After edit', { edit: currentEdit() });
  onClick('breaks', d => { S.broken = new Set(d.repair ? [] : BREAKS[d.name]()); renderBroken(); });
  onClick('parts', d => flip(d.all ? headsOf(d.all) : [d.part]));
  $('scan').onclick = findWhatMatters;
  onClick('effects', ({ look }) => {
    const [l, n] = look.split('.').map(Number);
    S.head = n;
    S.focus = S.pair = null;
    openStage(l + 1, 1);
    $('machine').scrollIntoView();
  });
  $('continueBroken').onclick = () => continueStories($('continueBroken'), $('brokenBoth'), 'With parts off', { broken: new Set(S.broken) });
  $('share').onclick = copyLink;
  addEventListener('hashchange', openLink);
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
    if ($('aucBox').open) renderAuc();
  });
  let width = innerWidth;
  addEventListener('resize', () => { if (innerWidth !== width) { width = innerWidth; renderFlow(false); renderStage(); renderScope(); if (runs.length) renderCurve(); } });
}

async function load() {
  const get = async path => { const r = await fetch(path); if (!r.ok) throw new Error(`${path}: ${r.status}`); return r; };
  const [m, merges, response] = await Promise.all([get('data/manifest.json').then(r => r.json()), get('data/merges.txt').then(r => r.text()), get('data/weights.bin')]);
  const total = +response.headers.get('content-length'), reader = response.body.getReader(), chunks = [];
  for (let size = 0; ;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    $('loadText').textContent = `Loading the model: ${(size / 1e6).toFixed(1)} MB of ${(total / 1e6).toFixed(1)} MB`;
    $('loadBar').style.width = 100 * size / total + '%';
  }
  setModel(build(m, await new Blob(chunks).arrayBuffer(), merges), m);
  S.sae = original;
  S.feature = original.focus[0];
}

try {
  await load();
  $('loading').hidden = true;
  $('machine').hidden = false;
  for (const id of ['text', 'next', 'story', 'share']) $(id).disabled = false;
  wire();
  if (!openLink()) { setText(EXAMPLES[0], true); findHardest(4); }
  await frame();
  renderMeaning();
} catch (error) {
  console.error(error);
  $('loadText').textContent = location.protocol === 'file:'
    ? 'This page needs a web server. In the docs folder run “python3 -m http.server”, then open localhost:8000.'
    : 'The model did not load. Check your connection and reload the page.';
}
