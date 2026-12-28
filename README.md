# Inside TinyStories

An interactive explainer that runs a real language model, [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M), in the browser. Type a sentence, follow attention through its eight blocks, inspect sparse autoencoder features, then change one feature and watch the prediction change. Inspired by [Transformer Explainer](https://poloclub.github.io/transformer-explainer/).

The site is plain HTML, CSS and JavaScript in `docs/`. There is no build step and no server code.

## Run it locally

```
cd docs && python3 -m http.server
```

Then open http://localhost:8000.

## Publish on GitHub Pages

Push the repository, then choose **Settings → Pages → Deploy from a branch → main, /docs**.

## Files

| Path | What it is |
|---|---|
| `docs/js/engine.js` | Tokenizer, model, sparse autoencoder and its training loop |
| `docs/js/app.js` | Everything drawn on the page |
| `docs/data/` | Model weights (scaled int16, 7.3 MB), tokenizer merges, SAE prompts |
| `tools/export.py` | Regenerates `docs/data/` by running cells from `TinyStories_Visual_Lab.ipynb` |
| `tools/parity.mjs` | Compares the JavaScript engine with PyTorch reference numbers |
| `*.ipynb` | The original labs |

## Regenerate and check

```
pip install torch transformers==4.57.3 matplotlib requests
python tools/export.py
node tools/parity.mjs
```

The SAE is retrained during export, so feature numbers and strengths can differ slightly between machines.
