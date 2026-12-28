// Openings and words that judge the labels in docs/js/labels.js on sentences they were not chosen from.
// They were written down before any of their results were seen, and used once. Do not use them to choose new labels:
// write a new list instead. An earlier list (30 other openings, 48 other words) rejected three of the four labels that
// were meant to hold at the time. "Somebody said it" passed that list and fails this one.
export const UNSEEN_OPENINGS = ['Sam said the', 'Mom said the', 'Lucy said the', 'Dad said that the', 'The man said the', 'He saw the', 'Dad saw the', 'Ben saw that the', 'She thought the', 'They thought the', 'He knew the',
 'In the kitchen the', 'On the farm the', 'At school the', 'Behind the house the', 'In the forest the', 'One night the', 'This morning the', 'After dinner the', 'Every morning the', 'The next morning the', 'Soon after the',
 'Then one day the', 'Still the', 'Sadly the', 'While the', 'If the', 'Here the', 'There the', 'Even the'];
export const UNSEEN_WORDS = {
  Animals: ['chicken', 'deer', 'hen', 'goose', 'whale', 'zebra', 'owl', 'parrot'],
  Food: ['rice', 'honey', 'jam', 'pasta', 'cherry', 'melon', 'cupcake', 'popcorn'],
  Vehicles: ['jet', 'sailboat', 'submarine', 'trolley', 'cart', 'minivan', 'raft', 'yacht'],
  Clothes: ['tie', 'sneaker', 'raincoat', 'swimsuit', 'jersey', 'cardigan', 'poncho', 'bonnet'],
  People: ['grandpa', 'lady', 'cousin', 'baker', 'clown', 'driver', 'son', 'daughter'],
  Things: ['flower', 'stone', 'clock', 'bottle', 'window', 'spoon', 'crayon', 'drum'],
};
