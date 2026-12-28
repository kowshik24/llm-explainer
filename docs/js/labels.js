// "Prove this label wrong": the sentences and the labels on trial. Sentences are "<opening> <word> was".
export const OPENINGS = ['The', 'And the', 'So the', 'The next day the', 'One day the', 'Yesterday the', 'Soon the', 'Outside the', 'In the park the', 'In the story the', 'Inside the house the', 'Near the pond the', 'I saw that the', 'Mia saw that the', 'Tom said the', 'They said the', 'We knew the'];
export const WORDS = {
  Animals: ['cat', 'dog', 'bird', 'cow', 'mouse', 'duck', 'bear', 'lion'],
  Food: ['apple', 'banana', 'orange', 'pear', 'bread', 'pizza', 'sandwich', 'cake'],
  Vehicles: ['car', 'bus', 'train', 'boat', 'plane', 'bike', 'ship', 'tractor'],
  Clothes: ['shirt', 'dress', 'hat', 'coat', 'sock', 'uniform', 'boot', 'scarf'],
  People: ['boy', 'girl', 'man', 'woman', 'king', 'queen', 'baby', 'child'],
  Things: ['toy', 'ball', 'tree', 'house', 'box', 'sun', 'robot', 'door'],
};
// A label holds when the feature fires for at least 9 in 10 sentences it describes and at most 1 in 20 others.
export const holds = ({ inside, outside }) => inside >= .9 && outside <= .05;
export const share = (rows, test) => { const chosen = rows.filter(test); return chosen.filter(r => r.strength > 0).length / chosen.length; };
// How often the feature fires for the sentences a label describes, and for the others.
export const rates = (rows, fits) => ({ inside: share(rows, fits), outside: share(rows, r => !fits(r)) });

// A label with an opening makes a claim about that opening only.
export const covered = (label, rows) => label.opening ? rows.filter(r => r.opening === label.opening) : rows;

// fits says which sentences the label describes. after is shown with the answer. unseen holds the two rates, in percent,
// on the openings and words in tools/unseen.mjs. The names must not give the answers away: of the four labels about topics
// two hold, and so do two of the four about openings. tools/parity.mjs checks all of this against the model.
const alive = r => r.group === 'Animals' || r.group === 'People';
export const LABELS = [
  { feature: 27, name: 'Animals and people', opening: 'In the park the', text: 'After “In the park the”, it fires when the word is an animal or a person.', fits: alive, unseen: [100, 0], after: 'It fires for all 16 animals and people here, and for nothing else.' },
  { feature: 57, name: 'Anything but animals and people', opening: 'Outside the', text: 'After “Outside the”, it fires for food, vehicles, clothes and other things.', fits: r => !alive(r), unseen: [94, 6], after: 'It stays silent for all 16 animals and people here, and fires for everything else.' },
  { feature: 27, name: 'Animals', opening: 'One day the', text: 'After “One day the”, it fires when the word is an animal.', fits: r => r.group === 'Animals', unseen: [100, 30], after: 'It does fire for every animal, but also for every person. The name is too narrow.' },
  { feature: 120, name: 'Animals and people', opening: 'Soon the', text: 'After “Soon the”, it fires when the word is an animal or a person.', fits: alive, unseen: [94, 19], after: 'It does fire for every animal and person, but also for most vehicles.' },
  { feature: 104, name: 'Somebody said it', text: 'It fires when the opening contains “said”.', fits: r => /\bsaid\b/.test(r.opening), unseen: [90, 8], after: 'The word makes almost no difference. This feature follows how the sentence opens.' },
  { feature: 77, name: 'Starts with “In”', text: 'It fires when the first word is “In”.', fits: r => /^In /.test(r.opening), unseen: [95, 8], after: 'Here it even tells “In” from “Inside”.' },
  { feature: 75, name: 'Starts with “The”', text: 'It fires when the first word is “The”.', fits: r => /^The /.test(r.opening + ' '), unseen: [55, 4], after: 'It also fires after “And the” and “So the”, which do not start with “The”.' },
  { feature: 0, name: 'Somebody saw it', text: 'It fires when the opening contains “saw”.', fits: r => /\bsaw\b/.test(r.opening), unseen: [83, 6], after: 'It also fires after “Near the pond the” and “Inside the house the”, where nobody sees anything.' },
];
