import { build, softmax, topIndices, Trainer, explained, auc } from './engine.js';
import { $, esc, pct, num, peak, frame, S, tok, model, original, manifest, setModel, last, stateAt, tokenHTML, tokenText, signed, violet, cells, mix, paint, showTip, hideTip, draw, onClick } from './shared.js';
import { renderFlow, renderStage, renderGuesses, openStage, stepCount, findHardest, renderScope, wireLayers } from './layers.js';
import { STORIES } from './stories.js';
import { wireTrial } from './trial.js';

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
  if (S.swap) S.swap = { at: S.swap.at, from: S.swap.from, word: S.swap.word };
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
  renderSwap(true);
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

// A label counts as failed below this score on fully new sentences. 50% is a coin flip.
const PASS = .6;
const featureName = f => {
  const i = S.sae.focus.indexOf(f), score = S.sae.scores?.[i]?.both;
  if (i < 0) return `#${f}`;
  const group = Object.keys(manifest.groups)[i].toLowerCase();
  return `#${f} ` + (score === undefined ? `(candidate for ${group})` : score < PASS ? `(failed as a label for ${group}, ${pct(score, 0)})` : `(${group}, ${pct(score, 0)} on new sentences)`);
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

// ---------- do the labels hold up? ----------

// The four kinds of sentence: the SAE's training set, and three sets that are new to it in different ways.
let data, collecting;
const sentenceSets = () => collecting ??= (async () => {
  let end = performance.now() + 10;
  const collect = async (openings, from, to) => {
    const X = [], labels = [];
    for (const [c, nouns] of Object.values(manifest.groups).entries()) for (const w of nouns.slice(from, to)) for (const o of openings) {
      X.push(...wasState(o, w));
      labels.push(c);
      if (performance.now() > end) { await frame(); end = performance.now() + 10; }
    }
    return { X: Float32Array.from(X), labels, rows: labels.map((_, r) => X.slice(r * model.d, (r + 1) * model.d)) };
  };
  const { trainOpenings, testOpenings, trainNouns } = manifest;
  return data = {
    train: await collect(trainOpenings, 0, trainNouns),
    nouns: await collect(trainOpenings, trainNouns),
    openings: await collect(testOpenings, 0, trainNouns),
    both: await collect(testOpenings, trainNouns),
  };
})();
const groupScore = ({ rows, labels }, c, read) => auc(rows.map(read), labels.map(l => l === c));

// Scores each group's feature on new sentences. rivals does the same for the best of the 64 raw numbers, also chosen on training sentences.
let rivals;
function scoreLabels(sae) {
  const onNew = (c, read) => ({ nouns: groupScore(data.nouns, c, read), both: groupScore(data.both, c, read) });
  sae.scores = sae.focus.map((f, c) => onNew(c, x => sae.encode(x)[f]));
  rivals ??= sae.focus.map((_, c) => {
    const scores = Array.from({ length: model.d }, (_, i) => groupScore(data.train, c, x => x[i]));
    const i = topIndices(scores.map(v => Math.max(v, 1 - v)), 1)[0], sign = scores[i] < .5 ? -1 : 1;
    return { i, sign, ...onNew(c, x => sign * x[i]) };
  });
}

function renderLabels() {
  const { scores, focus } = S.sae, groups = Object.keys(manifest.groups), atLeast = set => groups.filter((_, c) => rivals[c][set] >= scores[c][set]).length;
  $('labelTable').innerHTML = `<table><tr><th rowspan="2">Group</th><th colspan="3">SAE feature</th><th colspan="3">Best raw number</th></tr>
    <tr>${'<th></th><th>New nouns</th><th>New nouns and openings</th>'.repeat(2)}</tr>${groups.map((g, c) => `<tr><th>${g}</th><td>#${focus[c]}</td><td>${pct(scores[c].nouns, 0)}</td><td class="${scores[c].both < PASS ? 'failed' : ''}">${pct(scores[c].both, 0)}${scores[c].both < PASS ? ', failed' : ''}</td><td>${rivals[c].sign < 0 ? 'low ' : ''}number ${rivals[c].i + 1}</td><td>${pct(rivals[c].nouns, 0)}</td><td>${pct(rivals[c].both, 0)}</td></tr>`).join('')}</table>`;
  $('labelNote').innerHTML = `On fully new sentences, one raw number does at least as well as the feature in <b>${atLeast('both')} of ${groups.length}</b> groups. When only the nouns are new, it does so in <b>${atLeast('nouns')} of ${groups.length}</b>.`
    + (rivals[0].both >= scores[0].both ? ` So #${focus[0]} has not earned the name “animal feature” yet: plain number ${rivals[0].i + 1} finds animals at least as well.` : '');
}

// ---------- comparing two predictions ----------

function compare(box, before, ...others) {
  const all = [before, ...others], change = before.map((p, i) => Math.max(...others.map(q => Math.abs(q[i] - p)))), same = peak(change) < 5e-5;
  const rows = topIndices(same ? before : change, 7).sort((a, b) => before[b] - before[a]);
  const max = Math.max(...rows.flatMap(i => all.map(p => p[i]))), value = (p, i) => pct(p[i], all.length > 2 ? 0 : 1);
  $(box).innerHTML = rows.map(i => `<div class="pair">${tokenHTML(i)}<span class="pairBar">${all.map(p => `<i style="width:${100 * p[i] / max}%"></i>`).join('')}</span><span>${all.slice(0, -1).map(p => value(p, i) + ' → ').join('')}<b>${value(all.at(-1), i)}</b></span></div>`).join('');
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

// ---------- swapping one word ----------

// Sentence, word in it, replacement. The first five get a button, the rest are starting points for the examples above.
const SWAPS = [
  ['Lily had a cat. She loved to pet the', 'cat', 'dog'],
  ['Tom had a red ball. Tom liked to play with his red', 'ball', 'car'],
  ['The fish lived in the', 'fish', 'bird'],
  ['Lily was happy because she had a new', 'happy', 'sad'],
  ['Mia saw that the fox was', 'fox', 'pie'],
  ['Mia saw that the pie was', 'pie', 'fox'],
  ['Mia saw that the boy was', 'boy', 'fox'],
  ['Suddenly the fox was', 'fox', 'boy'],
  ['Once upon a time, there was a little', 'little', 'big'],
];
const layerName = l => l ? `after block ${l}` : 'at the start';
const favourite = p => topIndices(p, 1)[0];
// A token's 64 numbers right after a block, before the final rescale.
const rawState = (run, l, t) => l ? run.blocks[l - 1].after.subarray(t * model.d, (t + 1) * model.d) : stateAt(run, 0, t);

function chooseSwap(at, word = '') {
  S.swap = { at, from: S.ids[at], word };
  renderSwap(true);
}

// Runs the swapped sentence. Both sentences need the same number of tokens, so their squares line up.
function prepareSwap() {
  if (S.swap && S.ids[S.swap.at] !== S.swap.from) S.swap = null;
  if (!S.swap) {
    const known = SWAPS.find(s => s[0] === $('text').value);
    if (!known) return;
    const at = S.ids.findIndex(id => tok.decode([id]).trim() === known[1]);
    S.swap = { at, from: S.ids[at], word: known[2] };
  }
  const swap = S.swap;
  if (swap.ids || swap.error || !swap.word) return;
  const pieces = tok.encode((tok.decode([swap.from])[0] === ' ' ? ' ' : '') + swap.word), ids = S.ids.with(swap.at, pieces[0]);
  if (pieces[0] === swap.from) swap.error = 'That is the same word. Choose a different one.';
  else if (pieces.length > 1) swap.error = `The model splits “${esc(swap.word)}” into ${pieces.length} pieces. Choose a word that is one piece, so both sentences line up.`;
  else if (String(tok.encode(tok.decode(ids))) !== String(ids)) swap.error = 'That token is only part of a word. Choose a whole word to swap.';
  else {
    const run = model.forward(ids);
    Object.assign(swap, { ids, run, original: softmax(S.logits), swapped: softmax(model.logits(run)), cell: null, back: new Map() });
    swap.gap = moved(swap.original, swap.swapped);
  }
}

// Puts the original sentence's square into the swapped sentence and finishes the run.
function copySquare({ run, ids }, l, t) {
  const theirs = rawState(run, l, t), delta = rawState(S.run, l, t).map((v, i) => v - theirs[i]);
  return softmax(model.logits(model.forward(ids, { edit: { layer: l, position: t, delta } })));
}
// 1 means the original prediction is back, 0 means no nearer than before the copy.
const wayBack = (swap, p) => 1 - moved(p, swap.original) / swap.gap;

// The swapped word and everything after it. Long sentences keep the swapped word and the end.
function swapRows({ at }) {
  const rows = S.ids.map((_, t) => t).slice(at);
  return rows.length > 11 ? [at, ...rows.slice(-9)] : rows;
}
const backText = v => Math.round(100 * v) + '';

function renderSwap(wave = false) {
  prepareSwap();
  const swap = S.swap, ready = !!swap?.ids;
  draw('swaps', SWAPS.slice(0, 5).map(([text, from, to], i) => `<button data-key="${i}" data-swap="${i}" aria-pressed="${text === $('text').value && swap?.word === to && tokenText(swap.from) === from}">${from} → ${to}</button>`).join(''));
  draw('swapTokens', S.ids.map((id, t) => `<button data-key="${t}" data-at="${t}" aria-pressed="${t === swap?.at}" ${id === tok.eos ? 'disabled' : ''}>${tokenHTML(id)}</button>`).slice(-30).join(''));
  $('swapLabel').innerHTML = swap ? `Swap ${tokenHTML(swap.from)} for` : 'Select a word above, then swap it for';
  if (document.activeElement !== $('swapWord')) $('swapWord').value = swap?.word ?? '';
  $('swapWord').disabled = $('swapGo').disabled = !swap;
  $('swapError').textContent = '';
  if (swap?.error) $('swapError').innerHTML = swap.error;
  $('swapResult').hidden = !ready;
  if (!ready) return;

  const rows = swapRows(swap), columns = Array.from({ length: model.layers + 1 }, (_, l) => l), hidden = S.ids.length - swap.at - rows.length;
  let html = `<span></span>${columns.map(l => `<span>${l || 'Start'}</span>`).join('')}`;
  if (swap.at) html += `<span class="who">${swap.at} earlier</span><span class="note">No difference here. A token never sees the words after it.</span>`;
  for (const t of rows) {
    html += `<span class="who">${t === swap.at ? tokenHTML(swap.ids[t]) : tokenHTML(S.ids[t])}</span>` + columns.map(l => {
      const mine = rawState(S.run, l, t), theirs = rawState(swap.run, l, t), size = Math.hypot(...theirs), gap = mine.map((v, i) => v - theirs[i]);
      const back = swap.back.get(l + '.' + t), rms = size / 8, name = `${esc(tokenText(swap.ids[t]))} ${layerName(l)}`;
      return `<button data-key="${l}.${t}" data-cell="${l}.${t}" style="--c:${l}" aria-pressed="${swap.cell === l + '.' + t}" aria-label="Copy ${name}" data-tip="${name}: differs by ${pct(Math.hypot(...gap) / size, 0)} of its size${back === undefined ? '' : `. Copying it brings the prediction ${backText(back)}% of the way back`}">${cells(gap, 8, v => mix([214, 92, 0], Math.min(1, (Math.abs(v) / rms) ** .6)))}<span>${back === undefined ? '' : backText(back)}</span></button>`;
    }).join('');
    if (t === swap.at && hidden) html += `<span class="who">${hidden} between</span><span class="note">Not shown</span>`;
  }
  draw('swapGrid', html).classList.toggle('wave', wave);
  renderSwapResult();
  renderHandOff();
}

function renderSwapResult() {
  const swap = S.swap, { original, swapped, cell, gap } = swap;
  const [a, b] = [original, swapped].map(favourite);
  $('swapLegend').innerHTML = ['Original', 'Swapped', ...cell ? ['After the copy'] : []].map((n, i) => `<span><i class="s${i}"></i>${n}</span>`).join('');
  if (!cell) {
    compare('swapBars', original, swapped);
    $('swapNote').innerHTML = `The swap moves <b>${pct(gap, 0)}</b> of the chance. ${a === b ? `The favourite is still ${tokenHTML(a)}.` : `The favourite goes from ${tokenHTML(a)} to ${tokenHTML(b)}.`} Now select a square to copy it over from the original sentence.`;
    return;
  }
  const [l, t] = cell.split('.').map(Number), copied = copySquare(swap, l, t), back = wayBack(swap, copied), c = favourite(copied);
  compare('swapBars', original, swapped, copied);
  $('swapNote').innerHTML = `Only the square of ${tokenHTML(swap.ids[t])} ${layerName(l)} was copied. `
    + (back < -.005 ? `The prediction is now <b>${backText(-back)}%</b> further from the original.` : `The prediction is <b>${backText(back)}%</b> of the way back to the original.`)
    + (a !== b && c === a ? ` The favourite is ${tokenHTML(a)} again.` : '');
}

// Copies every square in turn, then says where the difference that matters sits after each block.
async function trySquares() {
  const swap = S.swap, keys = Array.from({ length: model.layers + 1 }, (_, l) => swapRows(swap).map(t => l + '.' + t)).flat();
  swap.back.clear();
  $('trySquares').disabled = true;
  for (const [i, key] of keys.entries()) {
    const back = wayBack(swap, copySquare(swap, ...key.split('.').map(Number)));
    swap.back.set(key, back);
    const button = $('swapGrid').querySelector(`[data-cell="${key}"]`);
    button.lastChild.textContent = backText(back);
    button.classList.toggle('carries', back >= .5);
    $('handOff').textContent = `Copying square ${i + 1} of ${keys.length}`;
    await frame();
    if (S.swap !== swap) break;   // a different swap needs a new scan
  }
  $('trySquares').disabled = false;
  if (S.swap?.ids) renderSwap();
}

function renderHandOff() {
  const swap = S.swap, rows = swapRows(swap), box = $('handOff');
  if (swap.back.size !== rows.length * (model.layers + 1)) { if (!swap.back.size) box.innerHTML = ''; return; }
  for (const b of $('swapGrid').querySelectorAll('[data-cell]')) b.classList.toggle('carries', swap.back.get(b.dataset.cell) >= .5);
  const runs = [];   // neighbouring blocks where the same token carries the answer
  for (let l = 0; l <= model.layers; l++) {
    const best = rows.reduce((a, t) => swap.back.get(l + '.' + t) > swap.back.get(l + '.' + a) ? t : a), v = swap.back.get(l + '.' + best), who = v >= .5 ? best : -1;
    if (runs.at(-1)?.who === who) Object.assign(runs.at(-1), { to: l, low: Math.min(runs.at(-1).low, v), high: Math.max(runs.at(-1).high, v) });
    else runs.push({ who, from: l, to: l, low: v, high: v });
  }
  const span = r => r.from === r.to ? (r.from ? `After block ${r.from}` : 'At the start') : `${r.from ? `After blocks ${r.from}` : 'From the start'} to ${r.from ? '' : 'block '}${r.to}`;
  const share = r => backText(r.low) === backText(r.high) ? backText(r.low) + '%' : `${backText(r.low)} to ${backText(r.high)}%`;
  box.innerHTML = `<h3>Where the answer is carried</h3><ul>${runs.map(r => `<li>${span(r)}: ${r.who < 0 ? `no single square brings back half. The best manages ${share(r)}.` : `${tokenHTML(swap.ids[r.who])}. Copying its square brings back ${share(r)}.`}</li>`).join('')}</ul>`;
}

// ---------- beat the model ----------

const ROUNDS = 10, NAMES = ['You', 'Model'];
// marks holds one [you, model] pair per finished round. now is the round on screen.
const game = { deck: [], marks: [], now: null };

function shuffle(list) {
  const a = list.slice();
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

function startGame() {
  if (game.deck.length < ROUNDS) game.deck = shuffle(STORIES);
  game.marks = [];
  nextRound();
  $('game').scrollIntoView();
}

// The model reads the same story and picks its likeliest word among the same four options.
function nextRound() {
  const [text, words, clue] = game.deck.pop(), p = softmax(model.logits(model.forward(tok.encode(text))));
  const options = words.split(' ').map(word => ({ word, p: p[tok.encode(' ' + word)[0]] }));
  game.now = { text, clue, answer: options[0].word, picks: [null, options.reduce((a, b) => b.p > a.p ? b : a).word], options: shuffle(options), free: favourite(p) };
  game.now.freeShare = p[game.now.free];
  renderGame();
  $('game').querySelector('.option').focus({ preventScroll: true });
}

function pickWord(word) {
  const { now } = game;
  now.picks[0] = word;
  game.marks.push(now.picks.map(w => w === now.answer));
  renderGame();
  $('game').querySelector('.go').focus({ preventScroll: true });
}

function renderGame() {
  const { now, marks } = game, points = NAMES.map((_, i) => marks.filter(m => m[i]).length);
  if (!now) {
    draw('game', `<div class="invite"><div><h2>Can you beat the model?</h2><p>Read a tiny story and guess the next word. The model gets the same story and the same four words.</p></div><button class="go" data-key="start" data-start="1">Play ${ROUNDS} rounds</button></div>`);
    return;
  }
  const score = `<div class="score">${NAMES.map((name, i) => `<b>${name}</b><span class="marks" aria-hidden="true">${Array.from({ length: ROUNDS }, (_, r) => `<i class="${marks[r] ? marks[r][i] ? 'hit' : 'miss' : ''}"></i>`).join('')}</span><output aria-label="${name}: ${points[i]} points">${points[i]}</output>`).join('')}</div>`;
  const stop = '<button data-key="stop" data-stop="1">Close game</button>';
  if (now.over) {
    const [you, it] = points;
    draw('game', `<div class="round"><div><h2>${you > it ? 'You beat the model' : you < it ? 'The model beat you' : 'It is a draw'}, ${you} to ${it}</h2>
      <p>You both did the same job: read the words so far, then choose the next one. That is the one task this model was trained for. Its misses are telling. In 5 of the 10 stories it gets wrong, it picks a word that already stood in the story, such as mouse, three or carrots, instead of following the clue.</p>
      <p class="hint">We wrote these stories for this page and hid a clue in each. Of all ${STORIES.length}, the model gets 10 right. Other stories would give another score.</p>
      <div class="controls"><button class="go" data-key="start" data-start="1">Play again</button>${stop}</div></div>${score}</div>`);
    return;
  }
  const done = now.picks[0] !== null, max = Math.max(...now.options.map(o => o.p)), [you, it] = done ? marks.at(-1) : [];
  const verdict = you ? it ? 'You both got it.' : 'Point for you.' : it ? 'Point for the model.' : 'Neither of you got it.';
  draw('game', `<div class="round"><div>
    <p class="hint">Round ${marks.length + !done} of ${ROUNDS}</p>
    <p class="tale">${esc(now.text)} <span class="gap">${done ? esc(now.answer) : '<span class="blank">missing word</span>'}</span></p>
    <div class="options" role="group" aria-label="Choose the next word">${now.options.map(({ word, p }) => `<button class="option ${done ? word === now.answer ? 'right' : now.picks.includes(word) ? 'wrong' : 'rest' : ''}" data-key="${word}" data-pick="${word}" ${done ? 'disabled' : ''}><b>${word}</b>${done ? `<span class="who">${NAMES.filter((_, i) => now.picks[i] === word).join(' and ')}</span><span class="track"><i style="width:${100 * p / max}%"></i></span><span>${pct(p)}</span>` : ''}</button>`).join('')}</div>
    <div class="verdict" aria-live="polite">${done ? `<p><b>${verdict}</b> ${now.clue}</p><p class="hint">Bars show the model’s chance for each word. Free to say anything, its favourite was ${tokenHTML(now.free)}, at ${pct(now.freeShare, 0)}.</p>` : '<p class="hint">The model has already chosen. Your turn.</p>'}</div>
    <div class="controls"><button class="go" data-key="next" data-next="1" ${done ? '' : 'disabled'}>${marks.length === ROUNDS ? 'See the result' : 'Next round'}</button><button data-key="inside" data-inside="1" ${done ? '' : 'disabled'}>Look inside this one</button>${stop}</div>
  </div>${score}</div>`);
}

function playGame(d) {
  if (d.start) startGame();
  else if (d.pick) pickWord(d.pick);
  else if (d.next && game.marks.length < ROUNDS) nextRound();
  else if (d.next) { game.now = { over: true }; renderGame(); }
  else if (d.inside) { S.writing = false; setText(game.now.text, true); $('machine').scrollIntoView(); }
  else if (d.stop) { game.now = null; renderGame(); }
}

// ---------- links that reopen the page as it is now ----------

function makeLink() {
  const q = new URLSearchParams({ text: $('text').value });
  if (S.stage !== null) { q.set('layer', S.stage); q.set('step', S.step); q.set('head', S.head); }
  if (S.focus !== null) q.set('token', S.focus);
  if (S.broken.size) q.set('off', [...S.broken].join(' '));
  if (S.swap?.ids) { q.set('swap', S.swap.at); q.set('for', S.swap.word); }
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
  if (q.has('swap') && S.ids[0] !== tok.eos) chooseSwap(whole('swap', last()), (q.get('for') ?? '').trim().slice(0, 24));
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
  renderControl(same ? null : moved(before, after));
}

// Two controls for an edit, both made of pushes of the same size. Random pushes point anywhere. Natural pushes are the
// difference between two real sentences, picked from all 13 openings. The fixed seeds make every visit show the same pushes.
const PUSHES = 200;
const surgerySeen = new Promise(done => new IntersectionObserver((entries, watcher) => { if (entries.some(e => e.isIntersecting)) { watcher.disconnect(); done(); } }).observe($('surgery')));
function seededRandom(a) {
  return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 2 ** 32; };
}
let latestControl;
async function renderControl(effect) {
  const mine = latestControl = {}, box = $('control');
  if (effect === null) { box.innerHTML = ''; return; }
  box.innerHTML = `<p class="hint">Comparing with ${2 * PUSHES} other pushes of the same size</p>`;
  const run = S.run, before = softmax(S.logits), { layer, delta } = currentEdit(), size = Math.hypot(...delta);
  await surgerySeen;
  await sentenceSets();
  await new Promise(done => setTimeout(done, 300));   // wait until the dial rests
  const real = Object.values(data).flatMap(set => set.rows), a = seededRandom(1), b = seededRandom(2);
  const makers = {
    random: () => Float32Array.from(delta, () => Math.sqrt(-2 * Math.log(1 - a())) * Math.cos(2 * Math.PI * a())),
    natural: () => { const i = Math.floor(b() * real.length), j = (i + 1 + Math.floor(b() * (real.length - 1))) % real.length; return real[i].map((v, n) => v - real[j][n]); },
  };
  const moves = { random: [], natural: [] };
  let end = 0;
  for (const kind in makers) while (moves[kind].length < PUSHES) {
    if (performance.now() > end) { await frame(); end = performance.now() + 10; }
    if (latestControl !== mine) return;
    const push = makers[kind](), scale = size / Math.hypot(...push);
    moves[kind].push(moved(before, softmax(model.logitsAfterEdit(run, layer, push.map(v => v * scale)))));
  }
  const max = 1.05 * Math.max(effect, ...moves.random, ...moves.natural), typical = {}, weaker = {};
  for (const kind in moves) { moves[kind].sort((x, y) => x - y); typical[kind] = moves[kind][PUSHES / 2]; weaker[kind] = moves[kind].filter(v => v < effect).length; }
  const strip = (kind, name) => `<h4>${name}</h4><div class="pushes" aria-hidden="true">${moves[kind].map(v => `<i style="left:${100 * v / max}%"></i>`).join('')}<b style="left:${100 * effect / max}%"></b></div>`;
  box.innerHTML = `<h3>Is that a lot?</h3>${strip('random', 'Random pushes')}${strip('natural', 'Natural pushes')}
    <p>This edit moves <b>${pct(effect, 0)}</b> of the chance. A random push of the same size typically moves <b>${pct(typical.random, 0)}</b>, a natural one <b>${pct(typical.natural, 0)}</b>. The edit beats <b>${weaker.random} of ${PUSHES}</b> random pushes and <b>${weaker.natural} of ${PUSHES}</b> natural ones${effect <= typical.natural ? ', so it does no more than a typical natural push' : ''}.</p>
    <p class="hint">Each thin line is one push. The thick orange line is your edit. Further right means a bigger change. A natural push is the difference between two real sentences, so it points in a direction the model really uses.</p>`;
}

// ---------- training ----------

const runs = [];

async function train() {
  const k = +$('k').value, status = $('trainStatus');
  $('trainGo').disabled = $('k').disabled = true;
  status.textContent = 'Running the model on the training sentences';
  await sentenceSets();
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
  const z = data.train.rows.map(x => run.sae.encode(x));
  run.sae.focus = Object.keys(manifest.groups).map((_, c) => {
    const member = data.train.labels.map(l => l === c), scores = run.sae.bias.map((_, f) => auc(z.map(row => row[f]), member));
    return topIndices(scores, 1)[0];
  });
  scoreLabels(run.sae);
  run.done = true;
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
  const row = (name, r, i) => `<tr><td>${name}</td><td>${r.sae.k}</td>${Object.values(data).map(set => `<td>${pct(explained(r.sae, set.X), 0)}</td>`).join('')}<td>#${r.sae.focus[0]}</td><td><button data-key="${i}" data-run="${i}" aria-pressed="${S.sae === r.sae}">${S.sae === r.sae ? 'In use' : 'Use it above'}</button></td></tr>`;
  draw('runs', `<table><tr><th>Run</th><th>At once</th><th>Training sentences</th><th>New nouns</th><th>New openings</th><th>Both new</th><th>Animal candidate</th><th></th></tr>${row('From the notebook', { sae: original }, -1)}${runs.filter(r => r.done).map((r, i) => row(`Yours ${i + 1}`, r, i)).join('')}</table>
    <p class="hint" style="margin-top:14px">Percentages show how much of the state the SAE explains. New nouns are easy for it, new openings are not. The animal candidate gets a new number each time. Feature numbers are arbitrary slots, so a number from one run says nothing about another. The scores on new openings also shift between runs, because each run starts from random weights. The notebook’s run was a lucky one: ten others trained with the same settings explained roughly 30% to 50% when both were new.</p>`);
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
  onClick('game', playGame);
  wireTrial({ stateOf: wasState, shuffle });
  onClick('swaps', d => { S.swap = null; setText(SWAPS[d.swap][0], true); });
  onClick('swapTokens', d => { chooseSwap(+d.at); $('swapWord').focus(); });
  $('swapForm').onsubmit = e => { e.preventDefault(); const word = $('swapWord').value.trim(); if (word) chooseSwap(S.swap.at, word); };
  onClick('swapGrid', ({ cell }) => { S.swap.cell = S.swap.cell === cell ? null : cell; renderSwap(); });
  $('trySquares').onclick = trySquares;
  $('continueBroken').onclick = () => continueStories($('continueBroken'), $('brokenBoth'), 'With parts off', { broken: new Set(S.broken) });
  $('share').onclick = copyLink;
  addEventListener('hashchange', openLink);
  $('k').oninput = e => $('kOut').textContent = e.target.value;
  $('trainGo').onclick = train;
  onClick('runs', d => {
    const done = runs.filter(r => r.done);
    S.sae = +d.run < 0 ? original : done[d.run].sae;
    S.feature = S.sae.focus[0];
    S.strength = 0;
    update();
    renderMeaning();
    renderRuns();
    renderLabels();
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
  $('machine').hidden = $('game').hidden = false;
  for (const id of ['text', 'next', 'story', 'share']) $(id).disabled = false;
  wire();
  renderGame();
  if (!openLink()) { setText(EXAMPLES[0], true); findHardest(4); }
  await frame();
  renderMeaning();
  await sentenceSets();
  scoreLabels(original);
  renderLabels();
  renderDictionary();
  renderMeaning();
  renderSurgery();
} catch (error) {
  console.error(error);
  $('loadText').textContent = location.protocol === 'file:'
    ? 'This page needs a web server. In the docs folder run “python3 -m http.server”, then open localhost:8000.'
    : 'The model did not load. Check your connection and reload the page.';
}
