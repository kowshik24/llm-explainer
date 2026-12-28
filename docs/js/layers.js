// The machine diagram. Selecting a layer expands it in place, one step at a time.
import { softmax, topIndices } from './engine.js';
import { $, esc, pct, num, peak, S, tok, model, last, stateAt, tokenHTML, tokenText, signed, violet, cells, square, draw, onClick } from './shared.js';

const ROWS = 9, ROW = 40, SIZE = 28, LEFT = 112, HEAD = 40, TILE = 58, TILE_GAP = 6;
const calm = matchMedia('(prefers-reduced-motion: reduce)'), wide = matchMedia('(min-width: 821px)');
const at = (a, t, n = model.d) => a.subarray(t * n, (t + 1) * n);
const size = a => Math.hypot(...a);
const focusToken = () => S.stage === model.layers + 1 ? last() : S.focus ?? last();
const firstShown = () => Math.max(0, S.ids.length - ROWS);
const shownTokens = () => S.ids.map((_, t) => t).slice(firstShown());
// Tall enough for the fullest step: one line per token, plus one for "earlier" tokens.
const stageHeight = () => S.stage === 0 || S.stage > model.layers ? 420 : Math.max(370, 132 + shownTokens().length * 33 + (firstShown() ? 34 : 0));
const stageName = s => s === 0 ? 'Embedding' : s > model.layers ? 'Next word' : `Block ${s}`;

// ---------- layout: a set of numbers that we can blend between two states ----------

let layout, shown = null, ticket;
function targetLayout() {
  const N = model.layers, s = S.stage, open = s !== null, full = $('machine').clientWidth;
  const W = Math.max(open ? 1184 : 660, wide.matches && !open ? full - 300 : full);
  const columns = Array.from({ length: N + 1 }, (_, i) => !open ? LEFT + i * (W - LEFT - SIZE - 8) / N : i < s ? LEFT + i * 6 : W - SIZE - 4 - (N - i) * 6);
  const rows = Math.min(S.ids.length, ROWS) * ROW, top = (open ? 66 + HEAD : 66) + (firstShown() ? ROW : 0);
  return {
    W, open: +open, top, columns,
    alpha: columns.map((_, i) => open && i !== s && i !== s - 1 ? .25 : 1),
    heads: Array.from({ length: N + 2 }, (_, i) => !open ? (i > N ? W - 40 : columns[i] + SIZE / 2) : W / 2 + (i - (N + 1) / 2) * 46 + (i === 0 ? -34 : i > N ? 34 : 0)),
    H: top + (open ? stageHeight() - HEAD : rows + 108),
  };
}
const blend = (a, b, t) => Array.isArray(a) ? a.map((v, i) => blend(v, b[i], t)) : a + (b - a) * t;

export function renderFlow(wave) {
  cancelAnimationFrame(ticket);
  layout = targetLayout();
  shown = S.stage;
  drawFlow(wave);
}

function animateFlow(done) {
  cancelAnimationFrame(ticket);
  const from = layout, to = targetLayout(), start = performance.now(), ms = calm.matches ? 1 : 800;
  const tick = now => {
    const u = Math.min(1, Math.max(0, now - start) / ms), eased = u < .5 ? 4 * u ** 3 : 1 - (2 - 2 * u) ** 3 / 2;
    layout = Object.fromEntries(Object.keys(to).map(k => [k, blend(from[k], to[k], eased)]));
    drawFlow(false);
    if (u < 1) ticket = requestAnimationFrame(tick); else done();
  };
  ticket = requestAnimationFrame(tick);
}

function stageBounds({ W, columns }, s) {
  return [s === 0 ? LEFT + 4 : columns[s - 1] + SIZE + 12, s > model.layers ? W - 4 : columns[s] - 12];
}

function drawFlow(wave) {
  const { W, H, open, top, columns, alpha, heads } = layout, N = model.layers;
  const hidden = firstShown(), tokens = shownTokens(), focus = focusToken();
  const y = t => top + (t - hidden) * ROW + ROW / 2, closed = 1 - open;
  const machine = $('machine');
  if (wide.matches) { machine.style.gridTemplateColumns = `minmax(0,1fr) ${270 * closed}px`; machine.style.columnGap = 30 * closed + 'px'; }
  else machine.style.gridTemplateColumns = machine.style.columnGap = '';
  const aside = $('output');
  aside.style.opacity = wide.matches ? closed : 1;
  aside.style.visibility = wide.matches && open > .98 ? 'hidden' : '';
  aside.style.height = wide.matches && open > 0 ? H + 'px' : '';

  let html = heads.map((x, s) => s > N && open < .5 ? '' : `<button class="col" data-key="s${s}" data-stage="${s}" aria-expanded="${S.stage === s}" aria-pressed="${S.stage === s}" style="left:${x}px;top:22px;${s > N ? `opacity:${open * 2 - 1}` : ''}" aria-label="Open ${stageName(s)}">${s === 0 || s > N ? stageName(s) : s}</button>`).join('');
  html += `<span class="colName" style="left:${W / 2}px;top:-3px">${open > .5 ? 'Select any layer. Select the open one again to close it.' : 'Select a layer to open it up'}</span>`;
  if (hidden) html += `<span class="earlier" style="top:${top - ROW + 4}px">${hidden} earlier</span>`;
  html += tokens.map(t => `<button class="row" data-key="t${t}" data-token="${t}" aria-pressed="${t === focus}" aria-label="Follow ${esc(tokenText(S.ids[t]))}" style="top:${y(t) - 16}px">${tokenHTML(S.ids[t])}</button>`).join('');

  let links = tokens.map(t => `<path d="M${columns[0] + SIZE},${y(t)}H${Math.max(columns[N], columns[0] + SIZE)}" stroke="#dcdcec" stroke-width="1.5"/>`).join('');
  if (closed > .02) for (let l = 0; l < N; l++) {
    const w = meanAttention(l, focus);
    const flows = tokens.filter(t => t <= focus).map(t => [y(t), w[t]]);
    if (hidden) flows.push([top - ROW / 2, w.slice(0, hidden).reduce((a, b) => a + b, 0)]);
    for (const [from, weight] of flows) if (weight > .02) {
      const a = columns[l] + SIZE, b = columns[l + 1], m = (a + b) / 2;
      links += `<path class="link" style="--c:${l + .5}" d="M${a},${from}C${m},${from} ${m},${y(focus)} ${b},${y(focus)}" fill="none" stroke="var(--attn)" stroke-width="${1 + 8 * weight}" stroke-opacity="${closed * (.18 + .7 * weight)}"/>`;
    }
  }
  if (closed > .02) {
    const layer = S.sae.layer, lx = columns[layer] + SIZE / 2, ly = y(last()), guessY = y(last()) + 34, fade = `opacity:${closed}`;
    links += `<g style="${fade}"><rect x="${columns[layer] - 5}" y="${ly - 19}" width="38" height="38" rx="7" fill="none" stroke="#e0a100" stroke-width="4"/><path d="M${lx},${ly + 20}V${ly + 28}M${lx},${ly + 52}V${ly + 66}" stroke="#e0a100" stroke-width="4"/></g>`;
    html += `<button class="lens" data-key="lens" data-lens="1" style="left:${lx}px;top:${ly + 64}px;${fade}">Microscope: ${S.z.filter(Boolean).length} active features</button>`;
    html += `<span class="earlier" style="top:${guessY - 6}px;${fade}">Guess so far</span>` + columns.map((x, l) => `<span class="guess" style="left:${x + SIZE / 2}px;top:${guessY - 4}px;${fade}" data-tip="If the model stopped ${l ? 'after block ' + l : 'at the embedding'}, this would be its top word">${S.guesses ? tokenHTML(S.guesses[l]) : ''}</span>`).join('');
  }
  html = `<svg aria-hidden="true">${links}</svg>` + html;
  for (let l = 0; l <= N; l++) {
    const max = peak(S.run.states[l].subarray(hidden * model.d)), front = l === shown || l === shown - 1;
    for (const t of tokens) html += `<span class="state" ${open < .5 ? `data-stage="${l}"` : ''} style="left:${columns[l]}px;top:${y(t) - 14}px;opacity:${alpha[l]};z-index:${front ? 2 : 1};--c:${l}" ${open < .5 ? `data-tip="“${esc(tokenText(S.ids[t]))}” ${l ? 'after block ' + l : 'before any block'}${l === N ? ' and a final rescale' : ''}: 64 numbers"` : ''}>${cells(stateAt(S.run, l, t), 8, v => signed(v, max))}</span>`;
  }
  const box = draw('flow', html);
  box.style.height = H + 'px';
  $('flowInner').style.width = W > $('flowInner').parentElement.clientWidth + 1 ? W + 'px' : '';
  box.classList.toggle('wave', !!wave);

  const stage = $('stage');
  stage.hidden = shown === null;
  if (shown !== null) {
    const [x0, x1] = stageBounds(layout, shown);
    stage.style.cssText = `left:${x0}px;width:${Math.max(0, x1 - x0)}px;top:${top - HEAD * open}px;height:${H - top + HEAD}px;opacity:${Math.min(1, open * 2)}`;
  }
  $('flowCaption').innerHTML = `Each small square holds 64 numbers. Blue is positive, red is negative. Violet lines show how much ${tokenHTML(S.ids[focus])} takes from each earlier token, averaged over 16 heads. Select another token to follow it.`;
  $('flowCaption').hidden = $('walk').hidden = S.stage !== null;
}

function meanAttention(l, t) {
  const T = S.ids.length, w = S.run.blocks[l].weights, out = new Array(T).fill(0);
  for (let n = 0; n < model.heads; n++) for (let s = 0; s <= t; s++) out[s] += w[(n * T + t) * T + s] / model.heads;
  return out;
}

export function renderGuesses() {
  const t = focusToken();
  S.guesses = S.run.states.map((_, l) => topIndices(l === model.layers ? model.unembed(stateAt(S.run, l, t)) : model.guess(stateAt(S.run, l, t)), 1)[0]);
  document.querySelectorAll('#flow .guess').forEach((el, l) => { el.innerHTML = tokenHTML(S.guesses[l]); });
}

// ---------- pieces that several steps share ----------

const chip = (v, max) => `<span class="num" style="background:rgb(${signed(v, max)});${Math.abs(v) > .6 * max ? 'color:#fff' : ''}">${num(v)}</span>`;
const chips = (values, max) => `<span class="nums">${[...values].map(v => chip(v, max)).join('')}</span>`;
const strip = (values, max, label) => cells(values, 64, v => signed(v, max), 'width:100%;height:22px', label ?? ((v, i) => `Number ${i + 1}: ${num(v, 3)}`));
const perToken = fn => shownTokens().map(t => `<div class="atRow" style="top:${(t - firstShown()) * ROW}px">${fn(t)}</div>`).join('');
const tokenBars = (scores, n = 4) => {
  const p = softmax(scores), top = topIndices(p, n);
  return top.map(i => `<div class="miniBar">${tokenHTML(i)}<i style="width:${100 * p[i]}%"></i><span>${pct(p[i], 0)}</span></div>`).join('');
};
const table = (heads, rows, total) => `<table><tr>${heads.map(h => `<th>${h}</th>`).join('')}</tr>${rows.map(r => `<tr class="${r.pick ? 'pick' : ''}"><th>${r[0]}</th>${r.slice(1).map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}${total ? `<tr class="total"><th>${total[0]}</th>${total.slice(1).map(c => `<td>${c}</td>`).join('')}</tr>` : ''}</table>`;

// Shows a 64-number dot product honestly: the biggest products, then the sum of the rest.
function dotTable(names, weights, x, total, bias) {
  const products = Array.from(x, (v, i) => v * weights[i]), order = topIndices(products.map(Math.abs), 4);
  const rest = products.reduce((a, b) => a + b, 0) - order.reduce((s, i) => s + products[i], 0);
  const rows = order.map(i => [`Number ${i + 1}`, num(x[i]), num(weights[i]), num(products[i])]);
  rows.push([`${x.length - 4} others`, '', '', num(rest)]);
  if (bias !== undefined) rows.push(['Bias', '', '', num(bias)]);
  return table(['', ...names, 'Product'], rows, ['Total', '', '', num(total)]);
}

// Three or more 64-number squares joined by + and =, on one colour scale.
function sum(parts, note) {
  const max = Math.max(...parts.map(p => peak(p[1])));
  const label = (_, i) => `Number ${i + 1}: ` + parts.map(p => num(p[1][i], 3)).join('  +  ').replace(/ {2}\+ {2}([^+]*)$/, '  =  $1');
  return `<div class="adding">${parts.map(([name, values], i) => `${i ? `<b class="op" style="--d:${i * .45 - .2}s">${i === parts.length - 1 ? '=' : '+'}</b>` : ''}<figure style="--d:${i * .45}s">${square(values, max, 148, label)}<figcaption>${name}</figcaption></figure>`).join('')}</div><p class="hint">${note}</p>`;
}

const headSelect = () => `<label class="headPick">Head <select data-headselect>${Array.from({ length: model.heads }, (_, h) => `<option value="${h}" ${h === S.head ? 'selected' : ''}>${h + 1} of ${model.heads}</option>`).join('')}</select></label>`;

// ---------- stage 0: embedding ----------

function embeddingParts() {
  const t = focusToken(), id = S.ids[t], E = model.w['wte.weight'], P = model.w['wpe.weight'], me = tokenHTML(id);
  const all = shownTokens(), max = peak(S.run.states[0].subarray(firstShown() * model.d));
  return [{
    short: 'Split', title: 'Split text into tokens',
    tile: () => perToken(i => `<small>${S.ids[i]}</small>`),
    full: () => {
      const raw = id === tok.eos ? [['start']] : tok.mergeSteps(tok.decode([id])).map(s => s.map(p => tok.decode([tok.ids.get(p)]).replace(/^ /, '·').replace(/\n/g, '↵')));
      return `<p class="lead">How ${me} is put together</p>${raw.slice(-7).map((step, i) => `<div class="merge" style="--d:${i * .45}s">${step.map(p => `<span>${esc(p)}</span>`).join('')}</div>`).join('')}<div class="merge" style="--d:${Math.min(7, raw.length) * .45}s"><b>Entry number ${id.toLocaleString('en')}</b></div>`;
    },
    text: `<p>The model cannot read letters. Text is first cut into tokens from a fixed list of 50,257 entries. The cutter starts with single characters and keeps joining the pair that was most useful when the list was made.</p><p>Common words end up as one token. Rarer names split into pieces, which is why “Mia” at the start of a sentence becomes two tokens.</p>`,
    more: 'This method is called byte-pair encoding. The list was made for GPT-2 and reused here, so it holds many words this little model never met in children’s stories.',
    side: () => table(['Token', 'Entry'], all.map(i => Object.assign([tokenHTML(S.ids[i]), S.ids[i].toLocaleString('en')], { pick: i === t }))),
  }, {
    short: 'Look up', title: 'Look up 64 numbers for each token',
    tile: () => perToken(i => square(at(E, S.ids[i]), max, SIZE)),
    full: () => {
      const rows = [-2, -1, 0, 1, 2].map(o => id + o).filter(i => i >= 0 && i < tok.vocab.length);
      return `<p class="lead">The embedding table, near entry ${id.toLocaleString('en')}</p><p class="hint">50,257 rows, 64 numbers each</p>${rows.map((i, n) => `<div class="tableRow ${i === id ? 'pick' : ''}" style="--d:${n * .12}s"><span>${i.toLocaleString('en')}</span>${tokenHTML(i)}${strip(at(E, i), max)}</div>`).join('')}<p class="hint">Rows next to each other are unrelated. Position in the list carries no meaning. Position in the 64-number space does.</p>`;
    },
    text: `<p>The entry number picks one row from a large table. That row is the token’s starting meaning, written as 64 numbers. Nobody typed these in. They began random and were adjusted during training.</p><p>Tokens used in similar ways ended up with similar rows. The list shows the closest rows to ${me} among all 50,257.</p>`,
    more: 'Closeness here is cosine similarity: 1 means two rows point the same way, 0 means they are unrelated.',
    side: () => {
      const own = at(E, id), scores = new Float32Array(tok.vocab.length);
      for (let v = 0; v < scores.length; v++) { let dot = 0, n = 0; for (let i = 0; i < model.d; i++) { const e = E[v * model.d + i]; dot += e * own[i]; n += e * e; } scores[v] = v === id ? -1 : dot / Math.sqrt(n); }
      return table([`Closest to ${me}`, 'Similarity'], topIndices(scores, 8).map(v => [tokenHTML(v), num(scores[v] / size(own))]));
    },
  }, {
    short: 'Place', title: 'Look up 64 numbers for the position',
    tile: () => perToken(i => square(at(P, i), max, SIZE)),
    full: () => `<p class="lead">The position table</p><p class="hint">One learned row for 1st, 2nd, 3rd and so on</p>${all.map((i, n) => `<div class="tableRow ${i === t ? 'pick' : ''}" style="--d:${n * .08}s"><span>${i + 1}</span>${tokenHTML(S.ids[i])}${strip(at(P, i), max)}</div>`).join('')}`,
    text: `<p>Order matters: “the fox saw Mia” is a different story from “Mia saw the fox”. The word rows alone say nothing about order, so the model has a second table with one row per position.</p><p>${me} is token ${t + 1}, so it receives row ${t + 1}, whatever the word is.</p>`,
    more: 'These rows are learned as well. Many newer models rotate the queries and keys instead, which serves the same purpose.',
    side: () => table(['', 'Size'], [['Word row', num(size(at(E, id)))], ['Position row', num(size(at(P, t)))]]) + '<p class="hint">Size is the length of the 64-number arrow.</p>',
  }, {
    short: 'Add', title: 'Add word and position',
    tile: () => perToken(() => '<b class="plus">+</b>'),
    full: () => sum([['Word', at(E, id)], [`Position ${t + 1}`, at(P, t)], ['Starting state', stateAt(S.run, 0, t)]], 'Move over any cell to see its sum.'),
    text: `<p>The two rows are added number by number. The result is the token’s <b>state</b>: 64 numbers that will travel through all eight blocks and be updated by each one.</p><p>From here on, every column in the diagram shows these states.</p>`,
    more: 'Adding looks lossy, but 64 dimensions leave enough room for the later layers to tell the two apart.',
    side: () => table(['Number', 'Word', 'Position', 'Sum'], [0, 1, 2, 3, 4].map(i => [i + 1, num(at(E, id)[i]), num(at(P, t)[i]), num(stateAt(S.run, 0, t)[i])])) + '<p class="hint">First 5 of 64.</p>',
  }];
}

// ---------- stages 1 to 8: one transformer block ----------

function blockParts(l) {
  const b = S.run.blocks[l - 1], T = S.ids.length, first = firstShown(), all = shownTokens(), t = focusToken(), me = tokenHTML(S.ids[t]);
  const d = model.d, dh = d / model.heads, h = S.head, name = `h.${l - 1}.`;
  const share = (to, from, head = h) => b.weights[(head * T + to) * T + from];
  const four = (a, i, head = h) => a.subarray(i * d + head * dh, i * d + (head + 1) * dh);
  const score = (to, from) => four(b.q, to).reduce((s, v, i) => s + v * four(b.k, from)[i], 0);
  const [to, from] = S.pair ??= [t, Math.max(0, t - 1)];
  const stateMax = peak(b.before.subarray(first * d));
  const qkMax = Math.max(...all.map(i => Math.max(peak(four(b.q, i)), peak(four(b.k, i))))), vMax = Math.max(...all.map(i => peak(four(b.v, i))));
  const mini = (a, max) => i => cells(four(a, i), 4, v => signed(v, max), 'width:14px;height:20px');

  return [{
    short: 'Q K V', title: 'Make queries, keys and values',
    tile: () => perToken(i => mini(b.q, qkMax)(i) + mini(b.k, qkMax)(i) + mini(b.v, vMax)(i)),
    full: () => `<div class="lead row2"><span>What each token asks, offers and carries</span>${headSelect()}</div>
      <div class="qkv"><span></span><b>State</b><b class="q">Query</b><b class="k">Key</b><b class="v">Value</b>${all.map((i, n) => `<span class="${i === t ? 'pick' : ''}">${tokenHTML(S.ids[i])}</span>${square(at(b.normed, i), peak(b.normed.subarray(first * d)), 28)}<span style="--d:${.1 + n * .05}s">${chips(four(b.q, i), qkMax)}</span><span style="--d:${.4 + n * .05}s">${chips(four(b.k, i), qkMax)}</span><span style="--d:${.7 + n * .05}s">${chips(four(b.v, i), vMax)}</span>`).join('')}</div>`,
    text: `<p>Each state is first <b>normalised</b>, meaning shifted and scaled to a steady size. Then three learned tables turn it into three short lists for every head:</p><ul><li><b class="q">Query</b>: what am I looking for?</li><li><b class="k">Key</b>: what do I offer to others?</li><li><b class="v">Value</b>: what will I hand over if chosen?</li></ul><p>The 64 numbers are divided among 16 heads, so each head works with lists of just 4.</p>`,
    more: 'Each head has its own tables, so each can search for something different. Block after block uses the same recipe with different learned tables.',
    side: () => `<h4>First query number of ${me}, head ${h + 1}</h4>` + dotTable(['State', 'Table'], model.w[name + 'attn.attention.q_proj.weight'].subarray(h * dh * d, (h * dh + 1) * d), at(b.normed, t), four(b.q, t)[0]),
  }, {
    short: 'Attend', title: 'Decide where to look',
    tile: w => perToken(i => cells(all.map(s => s > i ? -1 : share(i, s)), all.length, v => v < 0 ? [240, 240, 248] : violet(.05 + .95 * v), `width:${w}px;height:24px`)),
    full: w => {
      const n = all.length, cell = Math.max(12, Math.min(27, Math.floor((w - 170) / (3 * n)) - 1));
      const raw = all.map(i => all.map(s => score(i, s))), shade = (v, r) => { const lo = Math.min(...raw[r]), hi = Math.max(...raw[r]); return .08 + .92 * (v - lo) / (hi - lo || 1); };
      const grid = (kind, delay, value, title, legend) => `<figure class="mat" style="--d:${delay}s"><div style="grid-template-columns:repeat(${n},${cell}px);grid-auto-rows:${cell}px">${all.map((i, r) => all.map((s, c) => {
        const v = value(r, c), on = i === to && s === from ? 'pick' : '';
        if (v === null) return '<span class="masked"></span>';
        const word = `“${esc(tokenText(S.ids[i]))}” to “${esc(tokenText(S.ids[s]))}”: ${kind === 'share' ? pct(share(i, s)) : num(raw[r][c])}`;
        const style = `--d:${(delay + (r + c) * .04).toFixed(2)}s;background:rgb(${violet(kind === 'share' ? .05 + .95 * v : shade(v, r))})`;
        return s > i ? `<span style="${style}" data-tip="${word}"></span>` : `<button class="${on}" ${kind === 'share' ? `data-key="${i},${s}"` : 'tabindex="-1"'} data-to="${i}" data-from="${s}" style="${style};color:${v > .45 ? '#fff' : 'inherit'}" data-tip="${word}" aria-label="${word}">${kind === 'share' && v >= .1 && cell > 20 ? Math.round(100 * v) : ''}</button>`;
      }).join('')).join('')}</div><figcaption><b>${title}</b><span>${legend}</span></figcaption></figure>`;
      const arrow = delay => `<svg class="arrow" style="--d:${delay}s" width="16" height="12" aria-hidden="true"><path d="M0 6h13M9 1.5l5 4.5-5 4.5" fill="none" stroke="currentColor" stroke-width="2"/></svg>`;
      return `<div class="chain"><div class="matLabels" style="grid-auto-rows:${cell + 1}px">${all.map(i => tokenHTML(S.ids[i])).join('')}</div>
        ${grid('score', 0, (r, c) => raw[r][c], 'Dot product', 'dark is high in its row')}${arrow(.9)}
        ${grid('mask', 1.1, (r, c) => c > r ? null : raw[r][c], 'Mask', 'hide later tokens')}${arrow(2)}
        ${grid('share', 2.2, (r, c) => c > r ? null : share(all[r], all[c]), 'Softmax', 'percent, by row')}</div>
        <p class="heads16">${Array.from({ length: model.heads }, (_, k) => `<button data-key="h${k}" data-head="${k}" aria-pressed="${k === h}" aria-label="Head ${k + 1}">${cells(all.flatMap(i => all.map(s => s > i ? -1 : share(i, s, k))), n, v => v < 0 ? [240, 240, 248] : violet(.05 + .95 * v))}${k + 1}</button>`).join('')}</p>
        <button data-hardest="1" class="small">Find the head where ${tokenHTML(S.ids[to])} looks hardest at ${tokenHTML(S.ids[from])}</button>`;
    },
    text: `<p>Each row is one token looking at the others. Its query is multiplied with every key. A high <b>dot product</b> means the offer fits the question.</p><p>The <b>mask</b> hides later tokens, because the model must not peek at words it has yet to predict. <b>Softmax</b> turns each row into shares that add up to 100%.</p><p>Select any square to see its arithmetic. The 16 small grids are the other heads in this block, and each has its own habits.</p>`,
    more: 'Larger models divide each score by the square root of the key length to keep softmax gentle. TinyStories-1M skips that step. Only gaps between scores matter: adding 10 to a whole row would leave the shares unchanged. Attention shows where information could come from. It does not prove a word changed the answer.',
    side: () => {
      const q = four(b.q, to), k = four(b.k, from), rivals = all.filter(i => i <= to);
      return `<h4>${tokenHTML(S.ids[to])} looking at ${tokenHTML(S.ids[from])}, head ${h + 1}</h4>` + table(['', 'Query', 'Key', 'Product'], [0, 1, 2, 3].map(i => [`Number ${i + 1}`, num(q[i]), num(k[i]), num(q[i] * k[i])]), ['Score', '', '', num(score(to, from))])
        + `<h4>Against its rivals</h4>` + table(['Token', 'Score', 'Share'], rivals.map(i => Object.assign([tokenHTML(S.ids[i]), num(score(to, i)), pct(share(to, i))], { pick: i === from })))
        + (first ? `<p class="hint">${first} earlier tokens also compete but are not listed.</p>` : '');
    },
  }, {
    short: 'Collect', title: 'Collect what was found',
    tile: () => perToken(i => square(at(b.attended, i), peak(b.attended.subarray(first * d)), SIZE)),
    full: () => {
      const sources = all.filter(i => i <= t), mixedMax = peak(at(b.mixed, t));
      const early = [0, 1, 2, 3].map(i => { let s = 0; for (let j = 0; j < Math.min(first, t + 1); j++) s += share(t, j) * four(b.v, j)[i]; return s; });
      return `<div class="lead row2"><span>Share × value, for ${me}</span>${headSelect()}</div><div class="collect"><div>
        ${first ? `<div class="take"><span class="hint">${first} earlier</span><i></i><span></span>${chips(early, vMax)}</div>` : ''}
        ${sources.map((i, n) => `<div class="take" style="--d:${n * .1}s">${tokenHTML(S.ids[i])}<i><u style="width:${100 * share(t, i)}%"></u></i><span>${pct(share(t, i), 0)}</span>${chips(four(b.v, i).map(v => v * share(t, i)), vMax)}</div>`).join('')}
        <div class="take totalRow" style="--d:${sources.length * .1 + .2}s"><b>Head ${h + 1} total</b><i class="none"></i><span></span>${chips(four(b.mixed, t), vMax)}</div></div>
        <figure style="--d:1.2s">${cells(at(b.mixed, t), 4, v => signed(v, mixedMax), 'width:44px;height:220px', (v, i) => `Head ${Math.floor(i / 4) + 1}, number ${i % 4 + 1}: ${num(v, 3)}`)}<figcaption>All 16 heads</figcaption></figure>
        <figure style="--d:1.7s">${square(at(b.attended, t), peak(at(b.attended, t)), 104)}<figcaption>Mixed into 64</figcaption></figure></div>`;
    },
    text: `<p>Now information actually moves. ${me} takes a blend of the <b class="v">values</b>, weighted by the shares from the last step. A token with a 60% share contributes 60% of its value.</p><p>All 16 heads do this at once. Their results are lined up, 16 × 4 = 64 numbers, and one more learned table mixes them together.</p>`,
    more: 'This is the only place in the whole model where tokens exchange information. Everything else works on one token at a time.',
    side: () => {
      const sources = all.filter(i => i <= t);
      return `<h4>First number for head ${h + 1}</h4>` + table(['Token', 'Share', 'Value', 'Product'], sources.map(i => [tokenHTML(S.ids[i]), pct(share(t, i)), num(four(b.v, i)[0]), num(share(t, i) * four(b.v, i)[0])]).concat(first ? [['Earlier', '', '', num(four(b.mixed, t)[0] - sources.reduce((s, i) => s + share(t, i) * four(b.v, i)[0], 0))]] : []), ['Total', '', '', num(four(b.mixed, t)[0])]);
    },
  }, {
    short: 'Add', title: 'Add it to the state',
    tile: () => perToken(() => '<b class="plus">+</b>'),
    full: () => sum([['State before', at(b.before, t)], ['From attention', at(b.attended, t)], ['State now', at(b.middle, t)]], 'Move over any cell to see its sum. All three share one colour scale.'),
    text: `<p>The result does not replace the state of ${me}. It is <b>added</b> to it. The grey line running behind each token in the diagram is this running total.</p><p>So every block writes a small note onto a shared page, and later blocks can still read what earlier ones wrote.</p>`,
    more: 'This is called a residual connection. Without it, information would have to survive a complete rewrite in every block, and deep models would be very hard to train.',
    side: () => table(['', 'Size'], [['State before', num(size(at(b.before, t)))], ['Added by attention', num(size(at(b.attended, t)))]], ['State now', num(size(at(b.middle, t)))]) + '<p class="hint">Sizes do not simply add up. Notes that point in opposite directions cancel out.</p>',
  }, {
    short: 'Think', title: 'Think it over, one token at a time',
    tile: () => perToken(i => cells(at(b.neurons, i, 4 * d), 16, v => signed(v, peak(b.neurons.subarray(first * 4 * d))), 'width:28px;height:28px')),
    full: () => {
      const x = at(b.neuronsIn, t, 4 * d), y = at(b.neurons, t, 4 * d), max = peak(y), X = peak(x), Y = Math.max(...y, .5), px = v => 88 + 80 * v / X, py = v => 74 - 64 * v / Y;
      const curve = Array.from({ length: 61 }, (_, i) => { const u = X * (i / 30 - 1); return `${px(u).toFixed(1)},${py(.5 * u * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (u + .044715 * u ** 3)))).toFixed(1)}`; });
      return `<p class="lead">64 numbers in, 256 neurons, 64 numbers out</p><div class="think"><figure>${square(at(b.middle, t), peak(at(b.middle, t)), 76)}<figcaption>State of ${me}</figcaption></figure>
        <figure style="--d:.4s">${cells(y, 16, v => signed(v, max), 'width:176px;height:176px', (v, i) => `Neuron ${i + 1}: ${num(x[i])} in, ${num(v)} out`)}<figcaption>256 neurons</figcaption></figure>
        <figure style="--d:.9s">${square(at(b.thought, t), peak(at(b.thought, t)), 76)}<figcaption>Its conclusion</figcaption></figure>
        <figure style="--d:1.3s"><svg width="176" height="130" role="img" aria-label="Activation curve with this token’s 256 neurons"><path d="M5,74H171M88,6V104" stroke="#d9d9ea"/><polyline points="${curve.join(' ')}" fill="none" stroke="#a9a8c8" stroke-width="2"/>${Array.from(x, (v, i) => `<circle cx="${px(v).toFixed(1)}" cy="${py(y[i]).toFixed(1)}" r="3" fill="var(--attn)" fill-opacity=".45"/>`).join('')}<text x="4" y="126">held back</text><text x="170" y="126" text-anchor="end">passed on</text></svg><figcaption>The activation curve</figcaption></figure></div>`;
    },
    text: `<p>Attention gathered information. Now ${me} works on it alone. The 64 numbers, normalised again, feed 256 small detectors called <b>neurons</b>. Each one responds to its own pattern.</p><p>A curve then decides what passes: negative responses are squashed to almost nothing, positive ones go through. The survivors are combined back into 64 numbers.</p>`,
    more: 'This part is called the MLP, or feed-forward layer. The curve (GELU) matters: without a bend, two learned tables in a row would collapse into one and the model could only draw straight lines.',
    side: () => {
      const x = at(b.neuronsIn, t, 4 * d), y = at(b.neurons, t, 4 * d);
      return `<h4>${y.filter(v => v > 0).length} of 256 neurons pass something on</h4>` + table(['Strongest', 'In', 'Out'], topIndices(y, 6).map(i => [`Neuron ${i + 1}`, num(x[i]), num(y[i])]));
    },
  }, {
    short: 'Add', title: `Add again, and block ${l} is done`,
    tile: () => perToken(() => '<b class="plus">+</b>'),
    full: () => {
      const ask = state => tokenBars(model.guess(state));
      return `${sum([['State', at(b.middle, t)], ['From neurons', at(b.thought, t)], [`After block ${l}`, at(b.after, t)]], '').replace('adding', 'adding small3')}
        <p class="lead">If the model had to answer now, after ${me}</p><div class="lens3">${[[`Entering block ${l}`, b.before], ['After attention', b.middle], [`Leaving block ${l}`, b.after]].map(([n, a], i) => `<div style="--d:${.9 + i * .35}s"><h4>${n}</h4>${ask(at(a, t))}</div>`).join('')}</div>`;
    },
    text: l === model.layers
      ? `<p>This was the last block. The bars on the right are now the model’s real prediction for the word after ${me}.</p><p>Compare “entering” with “leaving” to see what block ${l} itself contributed.</p>`
      : `<p>The conclusion is added to the running total, and the updated state moves on to block ${l + 1}.</p><p>The bars translate each state into words, as if the remaining ${model.layers - l === 1 ? 'block' : `${model.layers - l} blocks`} did not exist. Early guesses are often odd: the state is still work in progress. Step through the blocks and watch the answer form.</p>`,
    more: 'Reading a middle state this way is known as the logit lens. It is a rough tool. A middle state may hold useful information that only later blocks know how to turn into words.',
    side: () => {
      const best = topIndices(softmax(model.guess(at(b.after, t))), 1)[0], w = meanAttention(l - 1, t), most = topIndices(w, 1)[0];
      return `<h4>Block ${l} in short, for ${me}</h4>` + table(['', ''], [['Looked most at', `${tokenHTML(S.ids[most])} ${pct(w[most], 0)}`], ['Added by attention', num(size(at(b.attended, t)))], ['Added by neurons', num(size(at(b.thought, t)))], ['Size on entry', num(size(at(b.before, t)))], ['Size on exit', num(size(at(b.after, t)))], ['Best guess', tokenHTML(best)]]);
    },
  }];
}

// ---------- stage 9: choosing the next word ----------

function outputParts() {
  const h = stateAt(S.run, model.layers, last()), me = tokenHTML(S.ids[last()]), E = model.w['wte.weight'];
  const top = topIndices(S.logits, 8), best = top[0], bestScore = S.logits[best], low = S.logits[top[7]] - 1;
  return [{
    short: 'Score', title: 'Score all 50,257 tokens',
    tile: () => `<div class="mid">${square(h, peak(h), 44)}</div>`,
    full: () => `<p class="lead">Final state of ${me}, compared with every row of the embedding table</p>${strip(h, peak(h))}<div class="scores">${top.map((i, n) => `<div class="scoreRow" style="--d:${.3 + n * .1}s">${tokenHTML(i)}${strip(at(E, i), peak(at(E, i)))}<i><u style="width:${100 * (S.logits[i] - low) / (bestScore - low)}%"></u></i><span>${num(S.logits[i])}</span></div>`).join('')}</div><p class="hint">The 8 best matches. Where the colours line up with the strip on top, the score rises.</p>`,
    text: `<p>Only the last token’s state is used, because its job is to know what comes next. After one more rescale it is compared with the row of every token in the list. The better the match, the higher the score.</p><p>It is the same table that turned words into numbers at the start, now used in reverse.</p>`,
    more: 'These raw scores are called logits. Sharing one table for both directions saves another 3.2 million weights, and the whole model has only about 3.7 million.',
    side: () => `<h4>Score of ${tokenHTML(best)}</h4>` + dotTable(['State', 'Row'], at(E, best), h, bestScore),
  }, {
    short: 'Softmax', title: 'Turn scores into chances',
    tile: () => `<div class="mid tall">${top.map(i => `<i style="width:${100 * softmax(S.logits, S.temperature)[i] / softmax(S.logits, S.temperature)[top[0]]}%"></i>`).join('')}</div>`,
    full: () => `<div class="lead row2"><span>From score to chance</span><label class="headPick">Temperature <output>${S.temperature.toFixed(1)}</output><input type="range" aria-label="Temperature" min="0.1" max="2" step="0.1" value="${S.temperature}" data-temperature></label></div><div id="softmaxTable">${softmaxTable()}</div>`,
    text: `<p>Scores can be any number. To become chances they are divided by the <b>temperature</b>, raised as a power, and scaled so that all 50,257 add up to 100%.</p><p>Drag the temperature. Low values stretch the gaps, so the favourite wins almost every time. High values shrink them, so unusual words get a chance.</p>`,
    more: 'Only the gap to the best score matters, so the table shows gaps. A gap of −1 at temperature 1 makes a word about 2.7 times less likely than the favourite.',
    side: () => `<h4>Chances add up</h4><p>The 8 words listed hold <b>${pct(top.reduce((s, i) => s + softmax(S.logits, S.temperature)[i], 0))}</b> of the total. The rest is spread over ${(tok.vocab.length - 8).toLocaleString('en')} other tokens.</p>`,
  }, {
    short: 'Pick', title: 'Roll the dice',
    tile: () => '<div class="mid"><svg width="30" height="30" aria-hidden="true"><rect x="2" y="2" width="26" height="26" rx="6" fill="none" stroke="currentColor" stroke-width="2.5"/><circle cx="10" cy="10" r="2.5"/><circle cx="20" cy="20" r="2.5"/><circle cx="15" cy="15" r="2.5"/></svg></div>',
    full: () => {
      const p = softmax(S.logits, S.temperature), rest = 1 - top.reduce((s, i) => s + p[i], 0);
      return `<p class="lead">Every word owns a slice as wide as its chance</p><div class="wheel"><div class="slices">${top.map((i, n) => `<span style="flex:${p[i]} 0 0;background:rgb(${violet(.85 - n * .09)});color:${n < 5 ? '#fff' : 'inherit'}" data-tip="${esc(tokenText(i))} ${pct(p[i])}">${p[i] > .075 ? esc(tokenText(i)) : ''}</span>`).join('')}<span class="restSlice" style="flex:${Math.max(rest, 0)} 0 0" data-tip="All other tokens ${pct(rest)}">${rest > .15 ? 'everything else' : ''}</span></div><b id="pointer"></b></div>
        <p id="rolled" class="finding" aria-live="polite">Nothing rolled yet.</p><p><button class="go" data-roll="1">Roll</button> <button data-add="1" disabled>Add it to the sentence</button></p>`;
    },
    text: `<p>The model does not decide on a word. It hands over chances, and a random number picks. That is why the same sentence can continue differently each time.</p><p>Once a word is added, the longer sentence goes through all eight blocks again to get the word after it. Writing a story is this loop, over and over.</p>`,
    more: 'Always taking the favourite sounds safer but tends to produce dull, repetitive text. Many systems first cut the list to the best few options and then roll.',
    side: () => table(['Token', 'Chance'], top.map(i => [tokenHTML(i), pct(softmax(S.logits, S.temperature)[i])])),
  }];
}

function softmaxTable() {
  const top = topIndices(S.logits, 8), p = softmax(S.logits, S.temperature);
  return table(['Token', 'Score', 'Gap to best', '÷ temperature', 'Chance', ''], top.map(i => { const gap = S.logits[i] - S.logits[top[0]]; return [tokenHTML(i), num(S.logits[i]), num(gap), num(gap / S.temperature), pct(p[i]), `<i class="chance" style="width:${120 * p[i] / p[top[0]]}px"></i>`]; }));
}

let rolled, addToken;
function roll(stage) {
  const p = softmax(S.logits, S.temperature), top = topIndices(S.logits, 8), u = Math.random();
  p[tok.eos] = 0;   // the end-of-story token has no visible text to add
  let edge = 0, i = 0;
  while (i < top.length && u >= edge + p[top[i]]) edge += p[top[i++]];
  if (i < top.length) rolled = top[i];
  else {   // landed on "everything else": walk through the remaining tokens
    rolled = top[0];
    for (let v = 0, left = u - edge; v < p.length; v++) if (!top.includes(v) && (left -= p[v]) < 0) { rolled = v; break; }
  }
  stage.querySelector('#pointer').animate([{ left: '0%' }, { left: '100%', offset: .3 }, { left: '10%', offset: .6 }, { left: 100 * u + '%' }], { duration: calm.matches ? 1 : 1100, easing: 'ease-in-out', fill: 'forwards' })
    .finished.then(() => {
      const note = stage.querySelector('#rolled');
      if (!note) return;
      note.innerHTML = `The roll was ${pct(u, 1)}, which lands on <b>${tokenHTML(rolled)}</b>.`;
      stage.querySelector('[data-add]').disabled = false;
    }, () => {});
}

const stageParts = s => s === 0 ? embeddingParts() : s > model.layers ? outputParts() : blockParts(s);

// ---------- an accordion of steps, used by the diagram and by the microscope ----------

function showParts(box, parts, step, width, animate) {
  const open = width - (parts.length - 1) * (TILE + TILE_GAP), old = box.querySelector('.inner');
  if (animate && old?.children.length === parts.length) {
    // Same layer, another step: let the CSS transition move the widths.
    const target = old.children[step];
    old.classList.remove('still');
    draw(target.querySelector('.full'), parts[step].full(open - 32));
    [...old.children].forEach((el, i) => { el.classList.toggle('open', i === step); el.querySelector('.partHead').setAttribute('aria-expanded', i === step); });
    return;
  }
  draw(box, `<div class="inner ${animate ? '' : 'still'}" style="width:${width}px">${parts.map((p, i) => `<div class="part ${i === step ? 'open' : ''}"><button class="partHead" data-key="p${i}" data-step="${i}" aria-expanded="${i === step}" aria-label="Step ${i + 1}: ${esc(p.title)}"><span>${p.short}</span><strong>${p.title}</strong></button><div class="tile">${p.tile(TILE - 8)}</div><div class="full" style="width:${open - 32}px">${i === step ? p.full(open - 32) : ''}</div></div>`).join('')}</div>`);
}

function showGuide(box, part, where, buttons) {
  const details = box.querySelector('details')?.open;
  draw(box, `<div class="guideText"><p class="where">${where}</p><h3>${part.title}</h3>${part.text}<details ${details ? 'open' : ''}><summary>Go deeper</summary><p>${part.more}</p></details><div class="guideNav">${buttons}</div></div><div class="side">${part.side()}</div>`);
}

// ---------- opening layers and moving between steps ----------

export const stepCount = s => s === 0 ? 4 : s > model.layers ? 3 : 6;
function neighbour(direction) {
  let s = S.stage, step = S.step + direction;
  if (step < 0) { s--; step = s < 0 ? 0 : stepCount(s) - 1; } else if (step >= stepCount(s)) { s++; step = 0; }
  return s < 0 || s > model.layers + 1 ? null : [s, step];
}

export function renderStage(animate = false) {
  if (S.stage === null) { $('guide').hidden = true; return; }
  const parts = stageParts(S.stage), [x0, x1] = stageBounds(targetLayout(), S.stage);
  showParts($('stage'), parts, S.step, x1 - x0, animate);
  const back = neighbour(-1), next = neighbour(1);
  const label = next && (next[0] === S.stage ? parts[next[1]].title : stageName(next[0]));
  $('guide').hidden = false;
  showGuide($('guide'), parts[S.step], `${stageName(S.stage)}${S.stage > 0 && S.stage <= model.layers ? ` of ${model.layers}` : ''}, step ${S.step + 1} of ${parts.length}`,
    `<button data-key="back" data-move="-1" ${back ? '' : 'disabled'}>Back</button><button class="go" data-key="next" data-move="1" ${next ? '' : 'disabled'}>${next ? 'Next: ' + label : 'You have seen every layer'}</button><button data-key="play" data-play="1" aria-pressed="${!!playing}">${playing ? 'Pause' : 'Play'}</button><button data-key="close" data-close="1">Close</button>`);
}

export function openStage(s, step = 0) {
  const from = S.stage;
  S.stage = s;
  S.step = step;
  if (s === null) {
    stopPlaying();
    renderStage();
    animateFlow(() => { shown = null; drawFlow(false); renderGuesses(); });
    return;
  }
  if (from !== s) {
    $('stage').innerHTML = '';
    shown = s;
    renderStage(true);
    animateFlow(() => {});
  } else renderStage(true);
  if (from === null) $('machine').scrollIntoView({ behavior: calm.matches ? 'auto' : 'smooth' });
  const scroller = $('flowInner').parentElement, x = stageBounds(targetLayout(), s)[0] + step * (TILE + TILE_GAP) - 14;
  setTimeout(() => scroller.scrollTo({ left: x, behavior: 'smooth' }), from === s ? 0 : 820);
}

let playing = null;
function stopPlaying() { clearInterval(playing); playing = null; }
function play() {
  playing = setInterval(() => { const n = neighbour(1); if (n) openStage(...n); else { stopPlaying(); renderStage(); } }, 8000);
  renderStage();
}

// Without a block, search all of them.
export function findHardest(block) {
  const T = S.ids.length, [to, from] = S.pair ??= [last(), Math.max(0, last() - 1)];
  let best = -1, where;
  S.run.blocks.forEach(({ weights }, l) => {
    if (block && l + 1 !== block) return;
    for (let h = 0; h < model.heads; h++) {
      const w = weights[(h * T + to) * T + from];
      if (w > best) { best = w; where = l + 1; S.head = h; }
    }
  });
  return where;
}

// ---------- the microscope, taken apart the same way ----------

function scopeParts() {
  const sae = S.sae, f = S.feature, raw = stateAt(S.run, sae.layer, last()), x = sae.normalize(raw), a = sae.detect(x), z = S.z;
  const order = topIndices(a, sae.k + 5).filter(i => a[i] > 0), row = m => m.subarray(f * sae.n, (f + 1) * sae.n);
  const rebuilt = sae.center.map((c, i) => { let s = c; for (let j = 0; j < z.length; j++) if (z[j]) s += z[j] * sae.dec[j * sae.n + i] * sae.scale; return s; });
  const bars = (max, height) => Array.from(a, (v, i) => `<i data-tip="Feature ${i}: ${num(v)}" style="height:${Math.max(1, height * v / max)}px;background:${z[i] ? '#e0a100' : '#b9b8d6'}"></i>`).join('');
  return [{
    short: 'Centre', title: 'Subtract the average state',
    tile: () => `<div class="mid">${square(x, peak(x), 44)}</div>`,
    full: () => sum([['State after block 4', raw], ['Minus the average', sae.center.map(v => -v)], ['What is special', raw.map((v, i) => v - sae.center[i])]], `Then everything is divided by ${num(sae.scale, 3)}, one fixed number that brings typical values close to 1.`),
    text: '<p>All sentences in the training set share a lot, since each ends in “was”. Subtracting the average leaves what is special about this one.</p>',
    more: 'The average and the scale were measured once, on the 480 training sentences, and stay fixed.',
    side: () => table(['Number', 'State', 'Average', 'Scaled'], [0, 1, 2, 3, 4].map(i => [i + 1, num(raw[i]), num(sae.center[i]), num(x[i])])) + '<p class="hint">First 5 of 64.</p>',
  }, {
    short: 'Detect', title: 'Ask 128 detectors',
    tile: () => `<div class="mid tall">${topIndices(a, 12).map(i => `<i style="width:${100 * a[i] / peak(a)}%"></i>`).join('')}</div>`,
    full: () => `<p class="lead">${a.filter(v => v > 0).length} of 128 detectors respond</p><div class="skyline">${bars(peak(a), 190)}</div><p class="hint">One bar per feature, 0 to 127. Amber ones survive the next step.</p>`,
    text: `<p>Every feature has a detector: 64 learned weights. Multiply them with the 64 numbers, add everything up, and you get the response. A negative result counts as zero.</p><p>The table works this out for feature #${f}. Select another feature in the grid below to change it.</p>`,
    more: 'This half is called the encoder. There are more features (128) than numbers (64) on purpose. A larger dictionary lets each entry stand for something more specific.',
    side: () => `<h4>Response of feature #${f}</h4>` + dotTable(['Scaled', 'Weight'], row(sae.enc), x, row(sae.enc).reduce((s, w, i) => s + w * x[i], sae.bias[f]), sae.bias[f]) + (a[f] ? '' : '<p class="hint">Not above zero, so this feature stays silent.</p>'),
  }, {
    short: 'Keep', title: `Keep only the strongest ${sae.k}`,
    tile: () => `<div class="mid tall">${topIndices(a, sae.k).map(() => '<i style="width:70%;background:#e0a100"></i>').join('')}</div>`,
    full: () => `<p class="lead">Ranked by response</p><div class="ranking">${order.map((i, n) => `${n === sae.k ? '<p class="cut">Cut: everything below becomes zero</p>' : ''}<div class="rankRow ${n < sae.k ? 'kept' : ''}" style="--d:${n * .07}s"><button data-key="r${i}" data-pickfeature="${i}" aria-pressed="${i === f}">#${i}</button><i style="width:${70 * a[i] / a[order[0]]}%"></i><span>${num(a[i])}</span></div>`).join('')}</div>`,
    text: `<p>Only the ${sae.k} strongest responses are kept. All others are set to zero. This is what makes the autoencoder <b>sparse</b>.</p><p>The strict limit is the whole trick: with few features allowed per sentence, each one has to be worth its place, and that makes them easier to interpret.</p>`,
    more: 'This version is called a TopK autoencoder. Allowing more features rebuilds the state better but makes each one harder to name. You can try that trade-off in the training section.',
    side: () => { const gap = a[order[sae.k - 1]] - (a[order[sae.k]] ?? 0); return `<h4>How close was the cut?</h4>` + table(['', 'Response'], [['Last one kept', num(a[order[sae.k - 1]] ?? 0, 3)], ['First one cut', num(a[order[sae.k]] ?? 0, 3)]], ['Gap', num(gap, 3)]) + '<p class="hint">A tiny gap means a slightly different sentence could swap these two.</p>'; },
  }, {
    short: 'Rebuild', title: 'Write the patterns back',
    tile: () => `<div class="mid">${square(rebuilt, peak(raw), 44)}</div>`,
    full: () => `<p class="lead">Can a few features stand in for 64 numbers?</p>${sum([['Rebuilt', rebuilt], ['Missed', raw.map((v, i) => v - rebuilt[i])], ['Real state', raw]], 'The less colour in the middle square, the better the features describe this state.')}`,
    text: '<p>Each kept feature owns a pattern of 64 numbers. The pattern is multiplied by the feature’s response, and all patterns are added on top of the average.</p><p>The SAE was trained for exactly this: rebuild the state as well as possible using only a few features. Below, you can switch each one off and see what it contributed.</p>',
    more: 'This half is called the decoder. What it misses is not lost: when you edit a feature later on, we keep the missed part, so only your edit changes.',
    side: () => { const miss = size(raw.map((v, i) => v - rebuilt[i])) ** 2, total = size(raw.map((v, i) => v - sae.center[i])) ** 2; return `<h4>Feature #${f} writes</h4>` + table(['Number', 'Pattern', '× response'], [0, 1, 2, 3].map(i => [i + 1, num(row(sae.dec)[i]), num(row(sae.dec)[i] * z[f])])) + `<p>Together the active features explain <b>${pct(Math.max(0, 1 - miss / total), 0)}</b>.</p>`; },
  }];
}

export function renderScope(animate = false) {
  const parts = scopeParts(), box = $('scope'), width = Math.max(700, box.parentElement.clientWidth);
  box.style.height = Math.max(360, 120 + (S.sae.k + 6) * 24) + 'px';
  showParts(box, parts, S.saeStep, width, animate);
  showGuide($('scopeGuide'), parts[S.saeStep], `Step ${S.saeStep + 1} of ${parts.length}`,
    `<button data-key="back" data-step="${S.saeStep - 1}" ${S.saeStep ? '' : 'disabled'}>Back</button><button class="go" data-key="next" data-step="${S.saeStep + 1}" ${parts[S.saeStep + 1] ? '' : 'disabled'}>${parts[S.saeStep + 1] ? 'Next: ' + parts[S.saeStep + 1].title : 'That is the whole SAE'}</button>`);
}

// ---------- wiring ----------

export function wireLayers(actions) {
  addToken = actions.addToken;
  const toggle = s => { stopPlaying(); openStage(S.stage === s ? null : s); };
  $('flow').addEventListener('click', e => {
    const el = e.target.closest('[data-stage],[data-token],[data-lens]');
    if (!el) return;
    if (el.dataset.lens) $('microscope').scrollIntoView();
    else if (el.dataset.token) {
      S.focus = +el.dataset.token;
      S.pair = null;
      renderFlow(false);
      renderGuesses();
      renderStage();
    } else toggle(+el.dataset.stage);
  });
  $('walk').onclick = () => openStage(0);
  $('how').onclick = () => openStage(model.layers + 1);
  onClick('stage', (d, button) => {
    stopPlaying();
    if (d.step) { if (+d.step !== S.step) openStage(S.stage, +d.step); }
    else if (d.head) { S.head = +d.head; renderStage(); }
    else if (d.to) { S.pair = [+d.to, +d.from]; renderStage(); }
    else if (d.hardest) { const l = findHardest(); if (l === S.stage) renderStage(); else openStage(l, 1); }
    else if (d.roll) { button.nextElementSibling.disabled = true; roll($('stage')); }
    else if (d.add) addToken(rolled);
  });
  $('stage').addEventListener('change', e => { if ('headselect' in e.target.dataset) { S.head = +e.target.value; renderStage(); } });
  $('stage').addEventListener('input', e => {
    if (!('temperature' in e.target.dataset)) return;
    $('temp').value = e.target.value;
    S.temperature = +e.target.value;
    $('tempOut').textContent = e.target.previousElementSibling.textContent = S.temperature.toFixed(1);
    actions.renderNext();
    draw('softmaxTable', softmaxTable());
  });
  onClick('guide', d => {
    if (d.play) { if (playing) { stopPlaying(); renderStage(); } else play(); return; }
    stopPlaying();
    if (d.close) openStage(null);
    else if (d.move) openStage(...neighbour(+d.move));
  });
  const scope = d => {
    if (d.pickfeature) return actions.selectFeature(+d.pickfeature);
    if (+d.step === S.saeStep) return;
    S.saeStep = +d.step;
    renderScope(true);
  };
  onClick('scope', scope);
  onClick('scopeGuide', scope);
  addEventListener('keydown', e => {
    if (S.stage === null || !['ArrowRight', 'ArrowLeft', 'Escape'].includes(e.key) || e.target.matches('input,select,textarea')) return;
    stopPlaying();
    const n = e.key === 'Escape' ? [null] : neighbour(e.key === 'ArrowRight' ? 1 : -1);
    if (n) openStage(...n);
  });
}
