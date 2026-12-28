// Checks the browser engine against PyTorch.
// Run: node tools/parity.mjs           everything
//      node tools/parity.mjs model     forward pass, tokenizer, SAE and edits only
//      node tools/parity.mjs training  JavaScript SAE training only
import { readFileSync } from 'node:fs';
import { STORIES } from '../docs/js/stories.js';
import { OPENINGS, WORDS, LABELS, covered, holds, rates, share } from '../docs/js/labels.js';
import { UNSEEN_OPENINGS, UNSEEN_WORDS } from './unseen.mjs';
import { build, softmax, Trainer, explained, auc } from '../docs/js/engine.js';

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
  const mute = without(['2.think']);
  check('switched-off thinking adds nothing', Math.max(...mute.blocks[2].thought.map(Math.abs)), 0);
  check('switched-off thinking changes the prediction', gap(end(mute), end(run)) > .01 ? 0 : 1, 0);
  check('without attention only the last word and its place count', gap(end(without(run.blocks.flatMap((_, l) => heads(l)))), end(model.forward(ids.map((id, t) => t === ids.length - 1 ? id : 0), { broken: new Set(run.blocks.flatMap((_, l) => heads(l))) }))), 0);
  const z = sae.encode(run.states[sae.layer].subarray(-model.d)), f = sae.focus[0];
  check('SAE features', gap(z, r.z), .01);
  check('SAE picks the same features', gap([...z].map(Boolean), r.z.map(Boolean)), 0);
  const cut = model.forward(ids, { edit: { layer: sae.layer, position: ids.length - 1, delta: sae.write(f, -z[f]) } });
  check('the fast edit equals the full run', gap(model.logitsAfterEdit(run, sae.layer, sae.write(f, 3)), model.logits(model.forward(ids, { edit: { layer: sae.layer, position: ids.length - 1, delta: sae.write(f, 3) } }))), 0);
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

if (only !== 'training') {
  console.log('Beat the model');
  const rounds = STORIES.map(([text, words]) => { const p = softmax(model.logits(model.forward(tok.encode(text)))); return words.split(' ').map(w => tok.encode(' ' + w)).map(ids => ids.length === 1 ? p[ids[0]] : NaN); });
  check('every option is one token', rounds.flat().filter(Number.isNaN).length, 0);
  const missed = STORIES.filter((_, i) => rounds[i][0] !== Math.max(...rounds[i])), picked = ([text, words]) => words.split(' ')[rounds[STORIES.findIndex(s => s[0] === text)].reduce((b, v, i, r) => v > r[b] ? i : b, 0)];
  check('5 misses repeat a word of the story, as the page says', Math.abs(missed.filter(s => s[0].match(/\w+/g).includes(picked(s))).length - 5), 0);
  check('ties count half', Math.abs(auc([1, 1], [true, false]) - .5), 0);
  check('the model gets 10 of 20 right, as the page says', Math.abs(rounds.filter(r => r[0] === Math.max(...r)).length - 10) + Math.abs(rounds.length - 20), 0);
}

if (only !== 'training') {
  console.log('Prove this label wrong');
  const sentences = (openings, words) => openings.flatMap(opening => Object.entries(words).flatMap(([group, list]) => list.map(word =>
    ({ opening, group, word, z: sae.encode(model.forward(tok.encode(`${opening} ${word} was`), { stopAfter: sae.layer }).states[sae.layer].subarray(-model.d)) }))));
  const page = sentences(OPENINGS, WORDS), fresh = sentences(UNSEEN_OPENINGS, UNSEEN_WORDS), freshWords = sentences([...new Set(LABELS.flatMap(l => l.opening ?? []))], UNSEEN_WORDS);
  const of = (label, rows) => covered(label, rows).map(r => ({ ...r, strength: r.z[label.feature] })), yes = (name, ok) => check(name, ok ? 0 : 1, 0);
  yes('the rule is 9 in 10 inside and 1 in 20 outside', holds({ inside: .9, outside: .05 }) && !holds({ inside: .899, outside: 0 }) && !holds({ inside: 1, outside: .051 }));
  yes('816 sentences, as the page says', page.length === 816);
  yes('30 new openings and 48 new words, none of them on the page', UNSEEN_OPENINGS.length === 30 && Object.values(UNSEEN_WORDS).flat().length === 48 && !UNSEEN_OPENINGS.some(o => OPENINGS.includes(o)) && !Object.values(UNSEEN_WORDS).flat().some(w => Object.values(WORDS).flat().includes(w)));
  const expected = [true, true, false, false, true, true, false, false], truth = LABELS.map(l => holds(rates(of(l, page), l.fits)));
  LABELS.forEach((l, i) => yes(`${l.name}${l.opening ? `, after "${l.opening}"` : ''} ${expected[i] ? 'holds' : 'is wrong'}`, truth[i] === expected[i]));
  LABELS.forEach(l => { const r = rates(of(l, l.opening ? freshWords : fresh), l.fits); check(`${l.name}: rates on new sentences, as the page says`, Math.max(Math.abs(100 * r.inside - l.unseen[0]), Math.abs(100 * r.outside - l.unseen[1])), .5); });
  yes('only the first label still holds on new sentences', LABELS.every((l, i) => (truth[i] && holds(rates(of(l, l.opening ? freshWords : fresh), l.fits))) === (i === 0)));
  // The best score anyone can get by reading a label's kind without testing it: topic or opening, broad or narrow, "starts with" or not.
  const kinds = [l => !!l.opening, l => /and/.test(l.name), l => /^Starts/.test(l.name)], best = read => { const seen = {}; LABELS.forEach((l, i) => (seen[read(l)] ??= [0, 0])[+truth[i]]++); return Object.values(seen).reduce((n, c) => n + Math.max(...c), 0); };
  check('labels a reader can guess from topic or opening', best(kinds[0]), 4);
  check('labels a reader can guess from every kind together', best(l => kinds.map(k => k(l)).join()), 5);
  const after = (i, test) => share(of(LABELS[i], page), test);
  yes('#27 after "One day the" fires for every person', after(2, r => r.group === 'People') === 1);
  yes('#120 after "Soon the" fires for most vehicles', after(3, r => r.group === 'Vehicles') > .5);
  yes('#77 tells "In" from "Inside"', after(5, r => r.opening === 'Inside the house the') < .1);
  yes('#75 fires after "And the" and "So the"', ['And the', 'So the'].every(o => after(6, r => r.opening === o) > .5));
  yes('#0 fires after "Near the pond the" and "Inside the house the"', ['Near the pond the', 'Inside the house the'].every(o => after(7, r => r.opening === o) > .5));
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
  const silent = sae.bias.map(() => 1);
  for (let r = 0; r < train.X.length; r += model.d) sae.encode(train.X.subarray(r, r + model.d)).forEach((v, f) => { if (v) silent[f] = 0; });
  check('61 of 128 features never fire on the 480 training sentences, as the page says', Math.abs(silent.reduce((a, b) => a + b) - 61) + Math.abs(train.labels.length - 480) + Math.abs(silent.length - 128), 0);
  const trainer = new Trainer(train.X, model.d), t0 = performance.now();
  const start = trainer.sae.bias.slice();
  let loss; for (let i = 0; i < 1000; i++) loss = trainer.step();
  console.log(`  1000 steps in ${Math.round(performance.now() - t0)} ms, loss ${loss.toFixed(4)}, explains`, explained(trainer.sae, train.X).toFixed(3), 'train,', explained(trainer.sae, test.X).toFixed(3), 'test');
  check('trained loss', loss, .04);
  check('training moves the bias', gap(start, trainer.sae.bias) > .01 ? 0 : 1, 0);
  const [nouns, opens] = [collect(manifest.trainOpenings, 12, 16), collect(manifest.testOpenings, 0, 12)].map(s => explained(sae, s.X));
  console.log('  new nouns only', nouns.toFixed(3), 'new openings only', opens.toFixed(3));
  check('new nouns are easy and new openings are not, as the page says', nouns > .9 && opens < .6 ? 0 : 1, 0);
}
process.exit(failed ? 1 : 0);
