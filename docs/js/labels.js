// "Prove this label wrong": the sentences and the labels on trial. Sentences are "<opening> <word> was".
export const WORDS = {
  Animals: ['cat', 'dog', 'bird', 'cow', 'mouse', 'duck', 'bear', 'lion'],
  Food: ['apple', 'banana', 'orange', 'pear', 'bread', 'pizza', 'sandwich', 'cake'],
  Vehicles: ['car', 'bus', 'train', 'boat', 'plane', 'bike', 'ship', 'tractor'],
  Clothes: ['shirt', 'dress', 'hat', 'coat', 'sock', 'uniform', 'boot', 'scarf'],
  People: ['boy', 'girl', 'man', 'woman', 'king', 'queen', 'baby', 'child'],
  Things: ['toy', 'ball', 'tree', 'house', 'box', 'sun', 'robot', 'dragon'],
};
// A label holds when the feature fires for at least 9 in 10 sentences it describes and at most 1 in 20 others.
export const holds = ({ inside, outside }) => inside >= .9 && outside <= .05;
export const share = (rows, test) => { const chosen = rows.filter(test); return chosen.filter(r => r.strength > 0).length / chosen.length; };
export const rates = (rows, fits) => ({ inside: share(rows, fits), outside: share(rows, r => !fits(r)) });

// fits says which sentences the label describes. after is shown with the answer. tools/parity.mjs checks both against the model.
export const LABELS = [
  { feature: 27, name: 'Animals', text: 'It fires when the sentence is about an animal.', fits: r => r.group === 'Animals', after: 'It fires for people even more often than for animals. “Living things” comes closer, but after some openings it stays silent for those too.' },
  { feature: 41, name: 'Fruit', text: 'It fires when the sentence is about a fruit.', fits: r => ['apple', 'banana', 'orange', 'pear'].includes(r.word), after: 'It mostly follows two words, orange and toy. Apple, banana and pear leave it silent.' },
  { feature: 67, name: 'Clothes', text: 'It fires when the sentence is about something you wear.', fits: r => r.group === 'Clothes', after: 'It picks up a few particular words. Uniform, coat and hat are among them, but bus and house set it off just as often.' },
  { feature: 88, name: 'The word “sandwich”', text: 'It fires when the sentence is about a sandwich.', fits: r => r.word === 'sandwich', after: 'It follows one word out of 48. All other food leaves it silent, so “food” would have been a wrong label.' },
  { feature: 0, name: 'Someone saw it', text: 'It fires when the sentence opens with “I saw that the” or “Mia saw that the”.', fits: r => r.opening.endsWith('saw that the'), after: 'The noun makes almost no difference. This feature describes how the sentence opens, not what it is about.' },
  { feature: 75, name: 'Starts with “The”', text: 'It fires when “The” is the very first word.', fits: r => r.opening === 'The', after: 'The noun makes almost no difference. This feature follows the start of the sentence, not its topic.' },
];
