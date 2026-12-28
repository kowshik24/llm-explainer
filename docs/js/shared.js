// Page state and drawing helpers used by app.js and layers.js.

export const $ = id => document.getElementById(id);
export const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
export const pct = (p, digits = 1) => (100 * p).toFixed(digits) + '%';
export const peak = a => a.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-6);
export const frame = () => new Promise(done => setTimeout(done));

export let tok, model, original, manifest;
export function setModel(parts, m) { ({ tok, model, sae: original } = parts); manifest = m; }
// Everything on the page is drawn from this state.
export const S = { ids: [], run: null, logits: null, temperature: 1, focus: null, head: 0, pair: null,
  stage: null, step: 0, saeStep: 0,   // stage 0 is the embedding, 1 to 8 are blocks, 9 picks the next word
  sae: null, feature: 0, off: new Set(), broken: new Set(), effects: null, swap: null, strength: 0, opening: 'Mia saw that the', others: false, words: [], writing: false };

export const last = () => S.ids.length - 1;
export const stateAt = (run, layer, t) => run.states[layer].subarray(t * model.d, (t + 1) * model.d);
export const tokenHTML = id => {
  if (id === tok.eos) return '<span class="tok">start</span>';
  const s = tok.decode([id]).replace(/\n/g, '↵');
  return `<span class="tok">${s[0] === ' ' ? '<span class="sp">·</span>' + esc(s.slice(1)) : esc(s)}</span>`;
};
export const tokenText = id => id === tok.eos ? 'start' : tok.decode([id]).trim() || 'space';

// ---------- small drawing helpers ----------

export const mix = (rgb, a) => rgb.map(c => 255 + (c - 255) * a);
export const signed = (v, max) => mix(v < 0 ? [208, 66, 31] : [22, 104, 208], .05 + .95 * Math.min(1, Math.abs(v) / max));
export const violet = w => mix([60, 50, 200], Math.min(1, w));

export function paint(canvas, values, columns, color) {
  canvas.width = columns;
  canvas.height = values.length / columns;
  const g = canvas.getContext('2d'), image = g.createImageData(canvas.width, canvas.height);
  values.forEach((v, i) => image.data.set([...color(v, i), 255], i * 4));
  g.putImageData(image, 0, 0);
  canvas.style.imageRendering = 'pixelated';
}

// Returns a canvas tag for an HTML string. draw() paints it once it is on the page.
let queued = [];
export function cells(values, columns, color, style = '', label) {
  queued.push([values, columns, color, label]);
  return `<canvas data-paint="${queued.length - 1}" style="${style}"></canvas>`;
}
export const square = (values, max, size, label) => cells(values, 8, v => signed(v, max), `width:${size}px;height:${size}px`, label ?? ((v, i) => `Number ${i + 1}: ${num(v, 3)}`));
export const num = (v, digits = 2) => v.toFixed(digits).replace(/^-(?=0\.?0*$)/, '').replace('-', '−');

const tip = $('tip');
export const hideTip = () => { tip.hidden = true; };
export function showTip(text, x, y) {
  tip.textContent = text;
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = Math.max(6, Math.min(innerWidth - box.width - 6, x - box.width / 2)) + 'px';
  tip.style.top = (y - box.height - 12 < 0 ? y + 20 : y - box.height - 12) + 'px';
}
addEventListener('pointermove', e => {
  const c = e.target;
  if (c.cellTip) {
    const b = c.getBoundingClientRect(), at = (v, size, n) => Math.max(0, Math.min(n - 1, Math.floor(v / size * n)));
    return showTip(c.cellTip(at(e.clientY - b.top, b.height, c.height) * c.width + at(e.clientX - b.left, b.width, c.width)), e.clientX, e.clientY);
  }
  const el = c.closest?.('[data-tip]');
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
export function draw(target, html) {
  const box = typeof target === 'string' ? $(target) : target, active = document.activeElement, key = box.contains(active) && active.dataset.key;
  box.innerHTML = html;
  for (const c of box.querySelectorAll('canvas[data-paint]')) {
    const [values, columns, color, label] = queued[c.dataset.paint];
    paint(c, values, columns, color);
    if (label) c.cellTip = i => label(values[i], i);
    c.removeAttribute('data-paint');
  }
  queued = [];
  if (key) box.querySelector(`[data-key="${CSS.escape(key)}"]`)?.focus({ preventScroll: true });
  return box;
}
export const onClick = (id, handler) => $(id).addEventListener('click', e => {
  const button = e.target.closest('button');
  if (button && !button.disabled) handler(button.dataset, button);
});
