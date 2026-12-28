"""Export TinyStories-1M and the notebook's sparse autoencoder for the web page.

Runs the model, dataset and SAE cells straight from TinyStories_Visual_Lab.ipynb, so the
notebook stays the single source of truth. Writes:

  docs/data/weights.bin    model weights as scaled int16, SAE weights as float32
  docs/data/manifest.json  where each tensor lives, plus the prompts used to train the SAE
  docs/data/merges.txt     GPT-2 tokenizer merges
  tools/fixtures.json      PyTorch reference numbers for tools/parity.mjs

Usage: python tools/export.py [work_dir]     (needs torch, transformers==4.57.3, matplotlib)
work_dir keeps the 49 MB model download out of the repository. Default: .work
"""
import json, os, shutil, sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
work = Path(sys.argv[1] if len(sys.argv) > 1 else root/'.work').resolve()
work.mkdir(parents=True, exist_ok=True)
out = root/'docs'/'data'
out.mkdir(parents=True, exist_ok=True)
os.chdir(work)

notebook = json.loads((root/'TinyStories_Visual_Lab.ipynb').read_text())
code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
ns = {}
for start in ['from pathlib import Path', 'import torch', 'groups = {', 'center = X.mean', 'def auc']:
    exec(next(c for c in code if c.startswith(start)), ns)

import torch
model, tok, enc, dec = (ns[k] for k in ['model', 'tok', 'enc', 'dec'])
center, scale, layer, groups = (ns[k] for k in ['center', 'scale', 'layer', 'groups'])

MAX_TOKENS = 256  # the page never runs longer inputs, and up to here local attention == global
tensors, blob = {}, bytearray()
def add(name, t, dtype):
    blob.extend(b'\0'*(-len(blob) % 4))
    tensors[name] = dict(offset=len(blob), shape=list(t.shape), dtype=dtype)
    t = t.detach().contiguous().double()
    if dtype == 'int16':
        tensors[name]['scale'] = unit = t.abs().max().item()/32767
        t = (t/unit).round()
    blob.extend(t.to(getattr(torch, dtype)).numpy().tobytes())

for name, t in model.state_dict().items():
    if name == 'lm_head.weight' or name.endswith(('attention.bias', 'masked_bias')):
        continue  # lm_head is tied to wte, the others are causal masks
    if name == 'transformer.wpe.weight':
        t = t[:MAX_TOKENS]
    add(name.removeprefix('transformer.'), t, 'int16')
add('sae.enc', enc.weight, 'float32')
add('sae.bias', enc.bias, 'float32')
add('sae.dec', dec.weight.T, 'float32')  # one row per feature
add('sae.center', center, 'float32')

(out/'weights.bin').write_bytes(blob)
shutil.copy('tiny/merges.txt', out/'merges.txt')
(out/'manifest.json').write_text(json.dumps(dict(
    tensors=tensors, layers=8, heads=16, width=64, maxTokens=MAX_TOKENS,
    sae=dict(layer=layer, k=ns['k'], width=ns['width'], scale=scale.item(), focus=ns['features']),
    groups={g: w.split() for g, w in groups.items()}, trainNouns=12,
    trainOpenings=ns['prefixes'], testOpenings=['Suddenly the', 'Mia saw that the', 'They said the'],
)))

@torch.no_grad()
def reference(text):
    batch = tok(text, return_tensors='pt')
    o = model(**batch, output_hidden_states=True, output_attentions=True, use_cache=False)
    h = o.hidden_states[layer][0, -1]
    z = ns['encode'](((h-center)/scale)[None])[0]
    f = ns['features'][0]
    def remove(module, args, output):
        v = output[0].clone()
        v[0, -1] -= scale*z[f]*dec.weight[:, f]
        return (v, *output[1:])
    hook = model.transformer.h[layer-1].register_forward_hook(remove)
    edited = model(**batch, use_cache=False).logits[0, -1].softmax(0)
    hook.remove()
    p = o.logits[0, -1].softmax(0)
    top = p.topk(20).indices
    numbers = lambda t: [round(v, 6) for v in t.flatten().tolist()]
    return dict(text=text, ids=batch.input_ids[0].tolist(),
                states=[numbers(s[0]) for s in o.hidden_states],
                attention=[numbers(a[0]) for a in o.attentions],
                z=numbers(z), top=top.tolist(), p=numbers(p[top]), edited=numbers(edited[top]))

(root/'tools'/'fixtures.json').write_text(json.dumps([reference(t) for t in [
    'Mia saw that the fox was', 'Mia saw that the pie was', 'Mia saw that the boy was', 'Suddenly the fox was',
    "Once upon a time, there was a little girl named Lily. She didn't like 3 naïve  dogs!\nShe said \"no\" 🦊"]]))
print(f'weights.bin {len(blob)/1e6:.1f} MB, candidate features {ns["features"]}')
