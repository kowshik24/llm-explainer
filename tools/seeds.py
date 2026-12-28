"""Retrains the notebook's sparse autoencoder with ten other seeds and reports how much each explains on fully new sentences.

Backs the sentence "ten others trained with the same settings explained roughly 30% to 50%" in docs/js/app.js.
The exact numbers depend on the PyTorch version: two versions gave 31% to 48% and 33% to 50%.
Run: python tools/seeds.py   (needs torch and transformers; downloads the model once)
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
NAME, LAYER = 'roneneldan/TinyStories-1M', 4
manifest = json.loads((Path(__file__).parent.parent / 'docs/data/manifest.json').read_text())
tok, model = AutoTokenizer.from_pretrained(NAME), AutoModelForCausalLM.from_pretrained(NAME).eval()


@torch.no_grad()
def states(openings, start, stop):
    texts = [f'{o} {noun} was' for nouns in manifest['groups'].values() for noun in nouns[start:stop] for o in openings]
    return torch.stack([model.transformer(**tok(t, return_tensors='pt'), output_hidden_states=True).hidden_states[LAYER][0, -1] for t in texts])


train, new = states(manifest['trainOpenings'], 0, 12), states(manifest['testOpenings'], 12, 16)
center = train.mean(0)
scale = (train - center).square().mean().sqrt()
train, new = (train - center) / scale, (new - center) / scale


def explained(seed, width=128, k=6, steps=1000):
    torch.manual_seed(seed)
    enc, dec = torch.nn.Linear(64, width), torch.nn.Linear(width, 64, bias=False)

    def rebuild(x):
        value, index = F.relu(enc(x)).topk(k, dim=1)
        return dec(x.new_zeros(len(x), width).scatter(1, index, value))

    adam = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=.003)
    for _ in range(steps):
        x = train[torch.randint(len(train), (96,))]
        loss = F.mse_loss(rebuild(x), x)
        adam.zero_grad()
        loss.backward()
        adam.step()
    with torch.no_grad():
        return (1 - (rebuild(new) - new).square().sum() / new.square().sum()).item()


scores = [explained(seed) for seed in range(10)]
for seed, score in enumerate(scores):
    print(f'seed {seed}: {score:.1%}')
print(f'range {min(scores):.0%} to {max(scores):.0%}')
raise SystemExit(0 if (round(10 * min(scores)), round(10 * max(scores))) == (3, 5) else 'The page says roughly 30% to 50%.')
