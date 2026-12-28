// Checks the browser engine against PyTorch.
// Run: node tools/parity.mjs           everything
//      node tools/parity.mjs model     forward pass, tokenizer, SAE and edits only
//      node tools/parity.mjs training  JavaScript SAE training only
import { readFileSync } from 'node:fs';
import { build, softmax, Trainer, explained } from '../docs/js/engine.js';

const read = p => readFileSync(new URL(p, import.meta.url));
const manifest = JSON.parse(read('../docs/data/manifest.json'));
const file = read('../docs/data/weights.bin');
const { tok, model, sae } = build(manifest, file.buffer.slice(file.byteOffset, file.byteOffset + file.length), read('../docs/data/merges.txt').toString());
const gap = (a, b) => { if (a.length !== b.length) return Infinity; let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const only = process.argv[2];
let failed = 0;
const check = (name, value, limit) => { const ok = value <= limit; failed += !ok; console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name}: ${value.toExponential(1)} (limit ${limit})`); };

if (only !== 'training') for (const r of JSON.parse(read('./fixtures.json'))) {
  console.log(JSON.stringify(r.text));
  const ids = tok.encode(r.text), run = model.forward(ids), p = softmax(model.logits(run));
  check('token ids', gap(ids, r.ids), 0);
  check('decode round trip', tok.decode(ids) === r.text ? 0 : 1, 0);
  check('states', Math.max(...run.states.map((s, l) => gap(s, r.states[l]))), .01);
  check('attention', Math.max(...run.blocks.map((a, l) => gap(a.weights, r.attention[l]))), .001);
  check('probabilities', gap(r.top.map(t => p[t]), r.p), .0005);
  check('block parts add up', Math.max(...run.blocks.map(b => gap(b.after, b.before.map((v, i) => v + b.attended[i] + b.thought[i])))), 1e-5);
  check('last guess is the prediction', gap(softmax(model.guess(run.blocks.at(-1).after.subarray(-model.d))), p), 1e-6);
  const without = keys => model.forward(ids, { broken: new Set(keys) }), end = r => model.logits(r), heads = l => Array.from({ length: model.heads }, (_, n) => `${l}.${n}`);
  check('nothing switched off changes nothing', gap(end(without([])), end(run)), 0);
  check('a switched-off head adds nothing', Math.max(...ids.flatMap((_, t) => [...without(['2.13']).blocks[2].mixed.subarray(t * model.d + 52, t * model.d + 56)].map(Math.abs))), 0);
  check('without attention only the last word and its place count', gap(end(without(run.blocks.flatMap((_, l) => heads(l)))), end(model.forward(ids.map((id, t) => t === ids.length - 1 ? id : 0), { broken: new Set(run.blocks.flatMap((_, l) => heads(l))) }))), 0);
  const z = sae.encode(run.states[sae.layer].subarray(-model.d)), f = sae.focus[0];
  check('SAE features', gap(z, r.z), .01);
  check('SAE picks the same features', gap([...z].map(Boolean), r.z.map(Boolean)), 0);
  const cut = model.forward(ids, { edit: { layer: sae.layer, position: ids.length - 1, delta: sae.write(f, -z[f]) } });
  check('probabilities after removal', gap(r.top.map(t => softmax(model.logits(cut))[t]), r.edited), .0005);
}

if (only !== 'training') {
  console.log('Copying a state between sentences');
  const [a, b] = ['Lily had a cat. She loved to pet the', 'Lily had a dog. She loved to pet the'].map(t => tok.encode(t)), [ra, rb] = [a, b].map(ids => model.forward(ids));
  const at = a.findIndex((id, t) => id !== b[t]), end = a.length - 1, raw = (r, l, t) => (l ? r.blocks[l - 1].after : r.states[0]).subarray(t * model.d, (t + 1) * model.d);
  const copy = (l, t) => softmax(model.logits(model.forward(b, { edit: { layer: l, position: t, delta: raw(ra, l, t).map((v, i) => v - raw(rb, l, t)[i]) } }))), target = softmax(model.logits(ra));
  check('earlier tokens match the original', Math.max(...rb.blocks.map((x, l) => gap(x.after.subarray(0, at * model.d), ra.blocks[l].after.subarray(0, at * model.d)))), 0);
  check('copying the swapped word at the start undoes the swap', gap(copy(0, at), target), 1e-5);
  check('copying the last token after the last block gives the original', gap(copy(model.layers, end), target), 1e-5);
  check('copying another token after the last block does nothing', gap(copy(model.layers, at), softmax(model.logits(rb))), 0);
}

if (only !== 'model') {
  console.log('Training in JavaScript');
  const collect = (openings, from, to) => {
    const rows = [], labels = [];
    Object.values(manifest.groups).forEach((nouns, c) => nouns.slice(from, to).forEach(noun => openings.forEach(o => {
      rows.push(...model.forward(tok.encode(`${o} ${noun} was`), { stopAfter: sae.layer }).states[sae.layer].subarray(-model.d));
      labels.push(c);
    })));
    return { X: new Float32Array(rows), labels };
  };
  const train = collect(manifest.trainOpenings, 0, 12), test = collect(manifest.testOpenings, 12, 16);
  console.log('  exported SAE explains', explained(sae, train.X).toFixed(3), 'train,', explained(sae, test.X).toFixed(3), 'test');
  const trainer = new Trainer(train.X, model.d), t0 = performance.now();
  let loss; for (let i = 0; i < 1000; i++) loss = trainer.step();
  console.log(`  1000 steps in ${Math.round(performance.now() - t0)} ms, loss ${loss.toFixed(4)}, explains`, explained(trainer.sae, train.X).toFixed(3), 'train,', explained(trainer.sae, test.X).toFixed(3), 'test');
  check('trained loss', loss, .04);
}
process.exit(failed ? 1 : 0);
