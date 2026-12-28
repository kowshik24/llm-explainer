// TinyStories-1M (GPT-Neo) and a TopK sparse autoencoder in plain JavaScript.
// Nothing here touches the page, so tools/parity.mjs can run it in Node.

export function readTensors(manifest, buffer) {
  const out = {};
  for (const [name, { offset, shape, dtype, scale }] of Object.entries(manifest.tensors)) {
    const n = shape.reduce((a, b) => a * b, 1);
    out[name] = dtype === 'float32'
      ? new Float32Array(buffer, offset, n)
      : Float32Array.from(new Int16Array(buffer, offset, n), v => v * scale);
  }
  return out;
}

export function softmax(x, temperature = 1) {
  let max = -Infinity, sum = 0;
  for (let i = 0; i < x.length; i++) if (x[i] > max) max = x[i];
  const p = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) sum += p[i] = Math.exp((x[i] - max) / temperature);
  for (let i = 0; i < x.length; i++) p[i] /= sum;
  return p;
}

export function topIndices(x, k) {
  const best = [];
  for (let i = 0; i < x.length; i++) {
    if (best.length === k && x[i] <= x[best[k - 1]]) continue;
    let j = best.length;
    while (j && x[best[j - 1]] < x[i]) j--;
    best.splice(j, 0, i);
    if (best.length > k) best.pop();
  }
  return best;
}

// ---------- GPT-2 byte-pair tokenizer ----------

export class Tokenizer {
  constructor(mergesText) {
    // GPT-2 ids are: 256 byte symbols, then one per merge in file order, then <|endoftext|>.
    const printable = b => (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const bytes = [...Array(256).keys()];
    const ordered = [...bytes.filter(printable), ...bytes.filter(b => !printable(b))];
    let extra = 256;
    this.byteToChar = [];
    for (const b of ordered) this.byteToChar[b] = String.fromCharCode(printable(b) ? b : extra++);
    this.charToByte = new Map(this.byteToChar.map((c, b) => [c, b]));
    const merges = mergesText.split('\n').slice(1).filter(Boolean);
    this.rank = new Map(merges.map((m, i) => [m, i]));
    this.vocab = [...ordered.map(b => this.byteToChar[b]), ...merges.map(m => m.replace(' ', '')), '<|endoftext|>'];
    this.ids = new Map(this.vocab.map((t, i) => [t, i]));
    this.eos = this.vocab.length - 1;
  }
  encode(text) {
    const pattern = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
    const ids = [];
    for (const [piece] of text.matchAll(pattern)) {
      ids.push(...this.mergeSteps(piece).at(-1).map(p => this.ids.get(p)));
    }
    return ids;
  }
  // Start from single bytes and keep joining the pair that was merged earliest in training.
  mergeSteps(piece) {
    const parts = [...new TextEncoder().encode(piece)].map(b => this.byteToChar[b]), steps = [parts.slice()];
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.rank.get(parts[i] + ' ' + parts[i + 1]);
        if (r < bestRank) [best, bestRank] = [i, r];
      }
      if (best < 0) break;
      parts.splice(best, 2, parts[best] + parts[best + 1]);
      steps.push(parts.slice());
    }
    return steps;
  }
  decode(ids) {
    const bytes = ids.flatMap(id => id === this.eos ? [] : [...this.vocab[id]].map(c => this.charToByte.get(c)));
    return new TextDecoder().decode(new Uint8Array(bytes));
  }
}

// ---------- Language model ----------

// The hot loop. Lengths are always multiples of 4 here, and unrolling makes it much faster.
function dot(a, i, b, j, n) {
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (const end = i + n; i < end; i += 4, j += 4) {
    s0 += a[i] * b[j]; s1 += a[i + 1] * b[j + 1]; s2 += a[i + 2] * b[j + 2]; s3 += a[i + 3] * b[j + 3];
  }
  return s0 + s1 + s2 + s3;
}

export class Model {
  constructor(manifest, tensors) {
    Object.assign(this, { layers: manifest.layers, heads: manifest.heads, d: manifest.width, maxTokens: manifest.maxTokens, w: tensors });
  }

  // edit = { layer, position, delta } adds delta to one token's state right after that block. Layer 0 is the embedding.
  // broken lists switched-off parts, which then add nothing: '3.12' is head 12 of block 3, '3.think' its neurons (blocks and heads count from 0).
  // stopAfter skips later blocks when only an early state is needed.
  forward(ids, { edit, broken, stopAfter = this.layers } = {}) {
    const { d, w } = this, T = ids.length;
    const h = new Float32Array(T * d);
    for (let t = 0; t < T; t++)
      for (let i = 0; i < d; i++) h[t * d + i] = w['wte.weight'][ids[t] * d + i] + w['wpe.weight'][t * d + i];
    const change = l => { if (edit?.layer === l) for (let i = 0; i < d; i++) h[edit.position * d + i] += edit.delta[i]; };
    change(0);
    const states = [h.slice()], blocks = [];
    for (let l = 0; l < stopAfter; l++) {
      blocks.push(this.block(h, T, l, broken));
      change(l + 1);
      states.push(l === this.layers - 1 ? this.norm(h, 'ln_f') : h.slice());
    }
    return { ids, states, blocks };
  }

  // Updates h in place and returns every intermediate result, so the page can show them.
  // With past (an earlier result for this block), h holds only the last token and the keys and values of earlier tokens are reused.
  block(h, T, l, broken, past) {
    const { d, heads } = this, dh = d / heads, name = `h.${l}.`, first = T - h.length / d;
    const before = h.slice(), normed = this.norm(h, name + 'ln_1');
    const at = name + 'attn.attention.';
    const q = this.linear(normed, at + 'q_proj', d), [k, v] = ['k', 'v'].map(n => {
      const own = this.linear(normed, at + n + '_proj', d);
      if (!past) return own;
      const all = past[n].slice();
      all.set(own, first * d);
      return all;
    });
    const mixed = new Float32Array(h.length), weights = past ? null : new Float32Array(heads * T * T);
    for (let n = 0; n < heads; n++) for (let t = first; t < T; t++) {
      const off = broken?.has(`${l}.${n}`);
      const scores = new Float32Array(t + 1);   // only this token and earlier ones
      const here = (t - first) * d + n * dh;
      for (let s = 0; s <= t; s++) scores[s] = dot(q, here, k, s * d + n * dh, dh);
      const a = softmax(scores);
      weights?.set(a, (n * T + t) * T);
      if (!off) for (let i = 0; i < dh; i++) {
        let sum = 0;
        for (let s = 0, j = n * dh + i; s <= t; s++, j += d) sum += a[s] * v[j];
        mixed[here + i] = sum;
      }
    }
    const attended = this.linear(mixed, at + 'out_proj', d);
    for (let i = 0; i < h.length; i++) h[i] += attended[i];
    const middle = h.slice(), neuronsIn = this.linear(this.norm(h, name + 'ln_2'), name + 'mlp.c_fc', 4 * d), neurons = new Float32Array(neuronsIn.length);
    const c = Math.sqrt(2 / Math.PI);
    for (let i = 0; i < neurons.length; i++) {
      const u = neuronsIn[i];
      neurons[i] = 0.5 * u * (1 + Math.tanh(c * (u + 0.044715 * u * u * u)));
    }
    const thought = this.linear(neurons, name + 'mlp.c_proj', d);
    if (broken?.has(l + '.think')) thought.fill(0);
    for (let i = 0; i < h.length; i++) h[i] += thought[i];
    return { before, normed, q, k, v, weights, mixed, attended, middle, neuronsIn, neurons, thought, after: h.slice() };
  }

  linear(x, name, outSize) {
    const W = this.w[name + '.weight'], b = this.w[name + '.bias'], inSize = W.length / outSize, T = x.length / inSize;
    const y = new Float32Array(T * outSize);
    for (let t = 0; t < T; t++) for (let o = 0; o < outSize; o++) {
      y[t * outSize + o] = dot(W, o * inSize, x, t * inSize, inSize) + (b ? b[o] : 0);
    }
    return y;
  }

  norm(x, name) {
    const { d } = this, g = this.w[name + '.weight'], b = this.w[name + '.bias'], y = new Float32Array(x.length);
    for (let t = 0; t < x.length; t += d) {
      let mean = 0, variance = 0;
      for (let i = 0; i < d; i++) mean += x[t + i] / d;
      for (let i = 0; i < d; i++) variance += (x[t + i] - mean) ** 2 / d;
      const s = Math.sqrt(variance + 1e-5);
      for (let i = 0; i < d; i++) y[t + i] = (x[t + i] - mean) / s * g[i] + b[i];
    }
    return y;
  }

  // Same result as logits(forward(ids, { edit })) for an edit on the last token, but much faster:
  // no earlier token can see the last one, so only that token has to run again.
  logitsAfterEdit(run, layer, delta) {
    const h = (layer ? run.blocks[layer - 1].after : run.states[0]).slice(-this.d).map((v, i) => v + delta[i]);
    for (let l = layer; l < this.layers; l++) this.block(h, run.ids.length, l, null, run.blocks[l]);
    return this.guess(h);
  }

  // Scores for every vocabulary entry, read from the last token's final state.
  logits(run) { return this.unembed(run.states[this.layers].subarray(-this.d)); }
  // What the model would say if it stopped at this state and skipped the remaining blocks.
  guess(state) { return this.unembed(this.norm(state, 'ln_f')); }
  unembed(h) {
    const { d } = this, E = this.w['wte.weight'];
    const out = new Float32Array(E.length / d);
    for (let v = 0; v < out.length; v++) out[v] = dot(E, v * d, h, 0, d);
    return out;
  }
}

// ---------- Sparse autoencoder ----------

export class SAE {
  // enc and dec hold one row of n numbers per feature.
  constructor({ enc, bias, dec, center, scale, k, layer, focus }) {
    Object.assign(this, { enc, bias, dec, center, scale, k, layer, focus, n: center.length, width: bias.length });
  }
  normalize(state) {
    return Float32Array.from(state, (v, i) => (v - this.center[i]) / this.scale);
  }
  // Every detector's response, before only the strongest k are kept.
  detect(x) {
    const a = new Float32Array(this.width);
    for (let f = 0; f < this.width; f++) a[f] = Math.max(0, dot(this.enc, f * this.n, x, 0, this.n) + this.bias[f]);
    return a;
  }
  encodeNormalized(x) {
    const a = this.detect(x), z = new Float32Array(this.width);
    for (const f of topIndices(a, this.k)) z[f] = a[f];
    return z;
  }
  encode(state) { return this.encodeNormalized(this.normalize(state)); }
  // What a feature adds to the model's 64 numbers at a given strength.
  write(f, strength) {
    return this.dec.slice(f * this.n, (f + 1) * this.n).map(v => v * strength * this.scale);
  }
}

// The notebook's training loop: Adam on mean squared error, one call per step.
export class Trainer {
  constructor(X, n, { width = 128, k = 6, layer = 4, batch = 96, lr = .003 } = {}) {
    const rows = X.length / n, center = new Float32Array(n);
    for (let i = 0; i < X.length; i++) center[i % n] += X[i] / rows;
    let square = 0;
    for (let i = 0; i < X.length; i++) square += (X[i] - center[i % n]) ** 2 / X.length;
    const uniform = (size, bound) => Float32Array.from({ length: size }, () => (2 * Math.random() - 1) * bound);
    this.sae = new SAE({ center, scale: Math.sqrt(square), k, layer, focus: [],
      enc: uniform(width * n, 1 / Math.sqrt(n)), bias: uniform(width, 1 / Math.sqrt(n)), dec: uniform(width * n, 1 / Math.sqrt(width)) });
    this.A = Float32Array.from(X, (v, i) => (v - center[i % n]) / this.sae.scale);
    this.params = [this.sae.enc, this.sae.bias, this.sae.dec].map(p => ({ p, g: new Float32Array(p.length), m: new Float32Array(p.length), v: new Float32Array(p.length) }));
    Object.assign(this, { n, rows, batch, lr, steps: 0 });
  }
  step() {
    const { n, sae, batch } = this, [ge, gb, gd] = this.params.map(q => q.g.fill(0));
    let loss = 0;
    for (let b = 0; b < batch; b++) {
      const r = Math.floor(Math.random() * this.rows), x = this.A.subarray(r * n, (r + 1) * n);
      const z = sae.encodeNormalized(x), error = Float32Array.from(x, v => -v), active = [];
      for (let f = 0; f < z.length; f++) if (z[f]) {
        active.push(f);
        for (let i = 0; i < n; i++) error[i] += z[f] * sae.dec[f * n + i];
      }
      for (let i = 0; i < n; i++) { loss += error[i] ** 2 / (n * batch); error[i] *= 2 / (n * batch); }
      for (const f of active) {
        let back = 0;
        for (let i = 0; i < n; i++) { back += error[i] * sae.dec[f * n + i]; gd[f * n + i] += error[i] * z[f]; }
        for (let i = 0; i < n; i++) ge[f * n + i] += back * x[i];
        gb[f] += back;
      }
    }
    const t = ++this.steps, c1 = 1 - .9 ** t, c2 = 1 - .999 ** t;
    for (const { p, g, m, v } of this.params) for (let i = 0; i < p.length; i++) {
      m[i] = .9 * m[i] + .1 * g[i];
      v[i] = .999 * v[i] + .001 * g[i] * g[i];
      p[i] -= this.lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8);
    }
    return loss;
  }
}

// How often a random member of the category scores above a random non-member (ties count half).
export function auc(scores, isMember) {
  let wins = 0, pairs = 0;
  for (let a = 0; a < scores.length; a++) if (isMember[a])
    for (let b = 0; b < scores.length; b++) if (!isMember[b]) {
      wins += scores[a] > scores[b] ? 1 : scores[a] === scores[b] ? .5 : 0;
      pairs++;
    }
  return wins / pairs;
}

export function explained(sae, states) {
  const { n } = sae;
  let miss = 0, total = 0;
  for (let r = 0; r < states.length; r += n) {
    const x = sae.normalize(states.subarray(r, r + n)), z = sae.encodeNormalized(x);
    for (let i = 0; i < n; i++) {
      let y = 0;
      for (let f = 0; f < z.length; f++) if (z[f]) y += z[f] * sae.dec[f * n + i];
      miss += (x[i] - y) ** 2;
      total += x[i] ** 2;
    }
  }
  return 1 - miss / total;
}

export function build(manifest, buffer, mergesText) {
  const t = readTensors(manifest, buffer);
  return {
    tok: new Tokenizer(mergesText),
    model: new Model(manifest, t),
    sae: new SAE({ ...manifest.sae, enc: t['sae.enc'], bias: t['sae.bias'], dec: t['sae.dec'], center: t['sae.center'] }),
  };
}
