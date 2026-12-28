# Inside TinyStories

An interactive explainer that runs a real language model, [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M), in the browser. Guess the next word against the model, type a sentence, open every layer in place and step through what it computes (embedding, eight blocks, next word), switch off any attention head or thinking step to see what matters, swap one word and trace where the difference goes, inspect sparse autoencoder features, try to prove their labels wrong, then change one feature and watch the prediction change. **Copy link** makes a URL that reopens the same sentence, layer, step, switches and swap. Inspired by [Transformer Explainer](https://poloclub.github.io/transformer-explainer/).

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
| `docs/js/layers.js` | The diagram, its expandable layers and their explanations |
| `docs/js/app.js` | Prompt, guessing game, share links, switches, word swaps, feature experiments, editing and training sections |
| `docs/js/stories.js` | Rounds for the guessing game |
| `docs/js/trial.js`, `docs/js/labels.js` | The “Prove this label wrong” exercise and the labels it uses |
| `docs/js/shared.js` | Page state and drawing helpers |
| `docs/data/` | Model weights (scaled int16, 7.3 MB), tokenizer merges, SAE prompts |
| `tools/export.py` | Regenerates `docs/data/` by running cells from `TinyStories_Visual_Lab.ipynb` |
| `tools/parity.mjs` | Compares the JavaScript engine with PyTorch reference numbers |
| `tools/page_test.py` | Opens the page in a browser and checks the exercise, the label scores and one edit |
| `tools/unseen.mjs` | Openings and words that judge the exercise’s labels on new sentences |
| `tools/seeds.py` | Retrains the SAE with ten other seeds |
| `*.ipynb` | The original labs |
| `Inside_TinyStories.html` | The first single-file prototype, kept for reference. The site does not use it |

## Regenerate and check

```
pip install torch transformers==4.57.3 matplotlib requests
python tools/export.py
node tools/parity.mjs
pip install playwright && playwright install chromium
python tools/page_test.py
```

GitHub runs both tests on every push.

The SAE is retrained during export, so feature numbers and strengths can differ slightly between machines. If they do, `parity.mjs` fails, and the feature numbers and texts in `docs/js/labels.js` need new choices. Choose them on other sentences than those in `tools/unseen.mjs`.

## Licence

The code is under the [MIT licence](LICENSE). It does not cover third-party files in this repository:

- **Model weights** in `docs/data/weights.bin` are converted from [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M) by Ronen Eldan and Yuanzhi Li. The author confirmed the MIT licence in [discussion #15](https://huggingface.co/roneneldan/TinyStories-1M/discussions/15).
- **Tokenizer merges** in `docs/data/merges.txt` come from the model's GPT-2 tokenizer.
- **Fonts** in `docs/fonts/` are Atkinson Hyperlegible Next and Mono, under the SIL Open Font License 1.1. Its text is next to the font files.
