# OLMoE from Scratch — in-browser demo

**Live:** https://rajeev-kumar-se.github.io/text-generation-demo/

A 16.37M-parameter OLMoE-style mixture-of-experts language model (64 SwiGLU
experts per layer, top-8 dropless routing, 3.98M active parameters per token)
trained from scratch on WikiText-103 and exported to per-row symmetric int8.
The forward pass runs **entirely in the browser** in plain JavaScript — no
backend, no API, no ONNX runtime, no WebGPU requirement.

This is a base language model, not an assistant. The prompt menu is closed on
purpose: a small set of fixed, curated WikiText-style continuations that the
model handles reasonably well. Free-form prompt input is intentionally not
supported. Each Generate run draws a fresh random sampling seed, so repeating
a prompt can produce a different completion.

## Evaluation

Training processed 382,779,392 tokens in 46,726 steps on one Tesla T4.
The browser uses the best validation checkpoint (step 46,000).

| WikiText-2 raw test | FP32 | Simulated INT8 |
| --- | ---: | ---: |
| Next-token accuracy | 43.32% | 43.34% |
| Perplexity per BPE token | 18.46 | 18.46 |
| Cross-entropy (nats/token) | 2.9157 | 2.9158 |

These are offline scores on 366,336 predictions in complete 256-token blocks.
The reported 1.194 bits/byte is approximate because it uses the entire file
size (1,290,590 bytes). Browser arithmetic can differ from INT8 simulation.
The tokenizer has 4,096 entries. The app displays the experts selected for
the latest generated token in each of the four layers.

## Deployment-only repository

This repository is published at
[`rajeev-kumar-se/text-generation-demo`](https://github.com/rajeev-kumar-se/text-generation-demo)
and contains just the static app and the pre-exported artifacts needed to run
it in a browser. It deliberately does **not** contain the training pipeline,
model definition, export code, tokenizer-training scripts, datasets,
checkpoints, or reports.

## What runs where

| Piece | Runtime artifact in this repo |
| --- | --- |
| Model weights | `model/olmoe_v2.bin` (int8 weights) + `model/olmoe_v2.json` (manifest with fp32 scales, config, token byte strings, eval metadata) |
| Architecture | Pre-exported `OLMoE` config: d=192, 4 blocks, 6 heads, RoPE θ=10,000, QK-Norm, 64 SwiGLU experts width 96, top-8, untied embeddings/head |
| Tokenizer | Byte-level BPE decoded from the pre-embedded base64 token byte table in the manifest — no tokenizer library needed |
| Inference | `olmoe_engine.js` — pure-JS int8 OLMoE forward pass (`RMSNorm`, QK-Norm, RoPE, KV-cached attention, top-8 MoE) required to run the app |
| App | `index.html`, `styles.css`, `app.js`; `data.js` carries pre-computed metrics and the closed prompt menu pre-tokenised into token-id lists |

## Files

- `index.html` — page layout and honest "what it can / cannot do" cards
- `styles.css` — warm editorial paper + dark routing console
- `app.js` — model loading, closed prompt menu, token-by-token streaming with a fresh random seed per run, live routing strip
- `olmoe_engine.js` — pure-JS int8 inference runtime with per-layer KV cache (needed by the browser app)
- `data.js` — pre-generated metrics + fixed prompt menu (token ids embedded; no build step needed at runtime)
- `model/olmoe_v2.bin`, `model/olmoe_v2.json` — int8 weights + manifest
- `favicon.svg`, `.nojekyll`

The shipped `data.js` and `model/` artifacts are pre-built; no model source
code or build step is required to run this static app.

## Local preview

From this repository root:

```commandline
python -m http.server 8000
# then open http://localhost:8000/
```

Browsers block fetching the model on `file://`, so open the page over HTTP.

## Deploying (GitHub Pages)

This public repo serves `main` from its repository root via GitHub Pages. To
redeploy, push to `main`; Pages rebuilds automatically (usually under a
minute). `.nojekyll` is required so Jekyll does not filter files.
`model/olmoe_v2.bin` (16.97 MB) is fetched once and cached by the browser.
There is no server process and no cost.

## Limitations

- 16.37M total / 3.98M active parameters, one seed, one time-bounded T4 run on
  WikiText-103. It is not OLMoE-1B-7B and does not approach modern LLM quality.
- No instruction tuning, no RLHF, no chat template, no factual grounding.
  Completions that sound factual may be wrong and drift or repeat after a
  sentence or two.
- Int8 quantisation is per output row with fp32 scales; routers and norms stay
  fp32. `model/olmoe_v2.json` records both fp32 and int8-simulated test metrics.
