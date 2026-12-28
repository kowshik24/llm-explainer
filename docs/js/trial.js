// "Prove this label wrong": visitors test a label on sentences of their choice, then judge it.
import { $, esc, pct, num, frame, original, draw, onClick, showTip, hideTip } from './shared.js';
import { OPENINGS, WORDS, LABELS, covered, holds, rates, share } from './labels.js';

const TESTS = 6;
const trial = { sentences: null, order: [], tests: [], opening: 'The', verdict: null, results: [] };
let stateOf, shuffle;
const sentence = r => `${r.opening} ${r.word} was`;
const fired = r => r.strength > 0;
const breaks = r => fired(r) !== trial.label.fits(r);

// Every opening with every word. The states are kept, so this runs once.
async function readSentences() {
  const list = [];
  let end = performance.now() + 10;
  for (const opening of OPENINGS) for (const [group, words] of Object.entries(WORDS)) for (const word of words) {
    list.push({ opening, group, word, features: original.encode(stateOf(opening, word)) });
    if (performance.now() > end) { await frame(); end = performance.now() + 10; }
  }
  return list;
}

async function start() {
  const button = $('trial').querySelector('button');
  button.disabled = true;
  if (!trial.sentences) button.textContent = 'Running the model';
  trial.sentences ??= await readSentences();
  trial.order = shuffle(LABELS);
  trial.results = [];
  nextLabel();
}

function nextLabel() {
  const label = trial.label = trial.order[trial.results.length];
  Object.assign(trial, { tests: [], verdict: null, opening: label.opening ?? 'The', rows: covered(label, trial.sentences).map(r => ({ ...r, strength: r.features[label.feature] })) });
  // The strongest sentences that fit the label, with as many different words as possible.
  const fitting = trial.rows.filter(r => label.fits(r) && fired(r)).sort((a, b) => b.strength - a.strength);
  const firstOfWord = fitting.filter((r, i) => fitting.findIndex(o => o.word === r.word) === i);
  trial.examples = [...new Set([...firstOfWord, ...fitting])].slice(0, 4);
  render();
  $('trial').querySelector('select, [data-word]').focus({ preventScroll: true });
  bringUp($('trial'));
}

function runTest(word) {
  trial.tests.push(trial.rows.find(r => r.opening === trial.opening && r.word === word));
  render();
  // Say the result next to the word, because the list of tests can be off screen.
  const button = $('trial').querySelector(`[data-key="${word}"]`), b = button.getBoundingClientRect();
  showTip(button.dataset.tip, b.left + b.width / 2, b.top);
}

function judge(verdict) {
  trial.verdict = verdict;
  const truth = holds(rates(trial.rows, trial.label.fits));
  trial.results.push({ truth, right: (verdict === 'holds') === truth, caught: trial.tests.some(breaks) });
  render();
  $('trial').querySelector('.go').focus({ preventScroll: true });
  bringUp($('trial').querySelector('.pickTest'));
}

// New text can start above the screen, mostly on phones.
function bringUp(el) {
  if (el.getBoundingClientRect().top < $('prompt').offsetHeight) el.scrollIntoView();
}

const evidence = (r, max, mark) => `<div class="proof"><span>${esc(sentence(r))}</span><i><u style="width:${100 * r.strength / max}%"></u></i><span>${fired(r) ? num(r.strength, 1) : 'silent'}</span>${mark ? `<b class="${breaks(r) ? 'breaks' : ''}">${breaks(r) ? 'breaks the label' : 'fits the label'}</b>` : ''}</div>`;

function chooser() {
  const full = trial.tests.length === TESTS, known = new Map([...trial.examples, ...trial.tests].filter(r => r.opening === trial.opening).map(r => [r.word, r]));
  const word = w => {
    const r = known.get(w);
    if (!r) return `<button class="noun" data-key="${w}" data-word="${w}" ${full ? 'disabled' : ''}>${w}</button>`;
    return `<button class="noun known ${fired(r) ? 'fires' : ''} ${breaks(r) ? 'breaks' : ''}" data-key="${w}" aria-disabled="true" data-tip="${fired(r) ? 'Fires at ' + num(r.strength, 1) : 'Silent'}. This ${breaks(r) ? 'breaks' : 'fits'} the label.">${w}</button>`;
  };
  const pick = trial.label.opening ? `<span>Opening: <b>${trial.opening}</b></span>` : `<label>Opening <select data-key="opening" data-opening>${OPENINGS.map(o => `<option ${o === trial.opening ? 'selected' : ''}>${o}</option>`).join('')}</select></label>`;
  return `<div class="controls">${pick}<span class="hint">${full ? 'All tests used. Time to decide.' : 'Now select a word. It turns amber if the feature fires.'}</span></div>`
    + Object.entries(WORDS).map(([group, words]) => `<div class="group"><b>${group}</b><div>${words.map(word).join('')}</div></div>`).join('');
}

function answer() {
  const { label, rows, tests, results } = trial, rate = rates(rows, label.fits), good = holds(rate), broken = tests.filter(breaks).length;
  const counter = rows.filter(r => !label.fits(r) && fired(r)).sort((a, b) => b.strength - a.strength)[0];
  const yours = good
    ? broken ? 'You did find an exception, but exceptions this rare are within the rule.' : `None of your tests broke it, and ${rows.some(breaks) ? 'almost nothing else' : 'no other sentence here'} would.`
    : broken ? `Your tests broke the label ${broken === 1 ? 'once. One break is a warning, and the full count confirms it' : broken + ' times, and the full count confirms it'}.` : `All your tests fit the label. “${esc(sentence(counter))}” would have broken it.`;
  const bar = (name, v) => `<div class="how"><span>${esc(name)}</span><i style="width:${100 * v}%"></i><span>${pct(v, 0)}</span></div>`;
  return `<div aria-live="polite"><h4>${results.at(-1).right ? 'You are right' : 'Not this time'}: the label ${good ? 'holds' : 'is wrong'}</h4>
    <p>Feature #${label.feature} fires for <b>${pct(rate.inside, 0)}</b> of the sentences the label describes and for <b>${pct(rate.outside, rate.outside && rate.outside < .01 ? 1 : 0)}</b> of the others. ${label.after}</p><p>${yours}</p></div>
    <h4>How often it fires, by word</h4>${Object.keys(WORDS).map(g => bar(g, share(rows, r => r.group === g))).join('')}${label.opening ? '' : `
    <h4>How often it fires, by opening</h4>${OPENINGS.map(o => bar(o, share(rows, r => r.opening === o))).join('')}`}`;
}

// The labels that held on this page, judged once more on openings and words nobody could choose.
function survivors() {
  const held = LABELS.filter(l => holds(rates(covered(l, trial.sentences).map(r => ({ ...r, strength: r.features[l.feature] })), l.fits)));
  const still = l => holds({ inside: l.unseen[0] / 100, outside: l.unseen[1] / 100 });
  return `<h4>Do the labels that held survive new sentences?</h4>
    <p>We wrote down 30 new openings and 48 new words before looking at their results, then judged the ${held.length} labels again. Labels about one opening keep it and get only new words.</p>
    <div class="scroll" tabindex="0" role="region" aria-label="Labels judged on new sentences"><div class="side survivors"><table><tr><th>Label</th><th>Fires when it should</th><th>When it should not</th><th>Verdict</th></tr>${held.map(l =>
    `<tr><th>${l.name}${l.opening ? `, after “${l.opening}”` : ''}</th><td>${l.unseen[0]}%</td><td>${l.unseen[1]}%</td><td class="${still(l) ? '' : 'failed'}">${still(l) ? 'still holds' : 'fails'}</td></tr>`).join('')}</table></div></div>
    <p>Only <b>${held.filter(still).length} of ${held.length}</b> still holds. The others came close, but the rule is the same as before. So “holds” above only means it held for the sentences on this page. A label is as good as the tests it has passed.</p>`;
}

function render() {
  hideTip();
  const { label, results, verdict, examples, tests } = trial;
  if (results.length === LABELS.length && verdict === null) {
    const wrong = results.filter(r => !r.truth), caught = wrong.filter(r => r.caught).length;
    draw('trial', `<h3 class="claim">You judged ${results.filter(r => r.right).length} of ${LABELS.length} labels correctly</h3>
      <p>Your own tests exposed ${caught} of ${wrong.length} wrong labels. Every example you were shown was real, for true and false labels alike. That is why examples cannot settle the question.</p>
      <p>The useful tests are the ones a label could fail. Try sentences it does not mention, where the feature should stay silent, and unusual ones it does mention, where it should fire.</p>
      ${survivors()}
      <div class="controls"><button class="go" data-key="start" data-start="1">Try again</button></div>`);
    return;
  }
  const max = Math.max(...examples.map(r => r.strength), ...tests.map(r => r.strength)), done = verdict !== null;
  draw('trial', `<p class="hint">Label ${results.length + !done} of ${LABELS.length}</p><h3 class="claim">${label.name}</h3><p>${label.text}</p>
    <div class="trialCols"><div class="shown"><h4>Examples that fit</h4>${examples.map(r => evidence(r, max)).join('')}</div>
    <div class="pickTest">${done ? answer() : `<h4>Choose a test</h4>${chooser()}`}</div>
    <div class="tried"><h4>Your tests, ${tests.length} of ${TESTS} used</h4><div class="slots">${tests.map(r => evidence(r, max, true)).join('')}${'<div class="proof empty"></div>'.repeat(TESTS - tests.length)}</div>
      <div class="controls">${done
        ? `<button class="go" data-key="next" data-next="1">${results.length === LABELS.length ? 'See the result' : 'Next label'}</button>`
        : ['holds', 'wrong'].map(v => `<button data-key="${v}" data-verdict="${v}" ${tests.length ? '' : 'disabled'}>${v === 'holds' ? 'The label holds' : 'The label is wrong'}</button>`).join('') + (tests.length ? '' : '<span class="hint">Run at least one test first.</span>')}</div>
    </div></div>`);
}

export function wireTrial(tools) {
  ({ stateOf, shuffle } = tools);
  draw('trial', `<button class="go" data-key="start" data-start="1">Judge ${LABELS.length} labels</button>`);
  onClick('trial', d => {
    if (d.start) start();
    else if (d.word) runTest(d.word);
    else if (d.verdict) judge(d.verdict);
    else if (d.next && trial.results.length < LABELS.length) nextLabel();
    else if (d.next) { trial.verdict = null; render(); }
  });
  $('trial').addEventListener('change', e => { trial.opening = e.target.value; render(); });
}
