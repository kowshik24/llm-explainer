// Rounds for "Beat the model": the story so far, four options with the right one first, and the clue.
// Every option is a single token. The model picks the right one in 10 of the 20 (checked by tools/parity.mjs).
export const STORIES = [
  ['Ben had a red hat and a blue hat. He lost the red one. Now Ben only has the', 'blue red big little', 'He lost the red hat, so the blue one is left.'],
  ['The mouse was tiny, but the elephant was very', 'big small happy sad', 'The word “but” promises the opposite of tiny.'],
  ['Max is a dog. When he hears the bell, he starts to', 'bark cry sing read', 'Max is a dog, and dogs bark.'],
  ['Lucy wanted to paint a tree. She dipped her brush in the green', 'paint grass tree water', 'A brush goes into paint. The tree is only what she wants to draw.'],
  ['There were three ducks in the pond. One flew away. Now there were only', 'two three four ten', 'Three take away one is two.'],
  ['The mouse ran into a tiny hole. The hole was too small for the', 'cat mouse hole ant', 'The mouse already fits, so someone bigger is stuck outside.'],
  ['Leo loved peas, but he did not like carrots. He ate all of his', 'peas carrots toys friends', 'He eats what he loves, and that is peas.'],
  ['Grandma could not see the small letters, so she put on her', 'glasses hat shoes coat', 'Glasses help with small letters. A hat does not.'],
  ['The boat had a hole in it, so it began to', 'sink fly sing shine', 'Water comes in through the hole.'],
  ['The old king had one daughter. One day she would be the', 'queen king best first', 'A daughter who rules is a queen.'],
  ['The sun went down and the sky got', 'dark bright hot big', 'No sun, no light.'],
  ['Anna gave her apple to Tom. Now the apple belongs to', 'Tom Anna Mom Sue', 'Anna gave it away, so it is Tom’s.'],
  ['It was raining, so Mom told Sam to take his', 'umbrella toy ball nap', 'Rain calls for an umbrella.'],
  ['Lily climbed to the top of the slide. Then she slid all the way', 'down up home around', 'From the top there is only one way to slide.'],
  ['Sam wanted a cookie, but his sister had eaten them all. The jar was', 'empty full big happy', 'All the cookies are gone.'],
  ['Kim fell off her bike and hurt her', 'knee bike friend toy', 'A knee is what you hurt when you fall.'],
  ['Mom said, "Do not touch the stove. It is very', 'hot fun cold pretty', 'She warns about the stove because it is hot.'],
  ['Billy found a lost puppy. He wanted to help it find its way', 'home down out up', 'A lost puppy needs to get home.'],
  ['Amy wanted to buy a toy, but she had no', 'money friends toys time', 'Buying takes money.'],
  ['The sun was hot. The snowman began to', 'melt dance sing cry', 'Snow melts in the sun.'],
];
