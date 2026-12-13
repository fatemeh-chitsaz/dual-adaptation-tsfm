# Dual Adaptation of Time-Series Foundation Models for Financial Forecasting

**Fatemeh Chitsaz, Saman Heratizadeh** · School of Intelligent Systems, University of Tehran
*1st ICML Workshop on Foundation Models for Structured Data, Vancouver, 2025*

📄 Paper: [OpenReview](https://openreview.net/pdf?id=SSdBpVNYxd) · 🏛️ [ICML 2025 poster page](https://icml.cc/virtual/2025/47503) · 🖼️ [Poster (PDF)](results/poster.pdf) · 🤗 Weights: [fatemeh-chitsaz/dual-adaptation-tsfm](https://huggingface.co/fatemeh-chitsaz/dual-adaptation-tsfm)

Stock prices are noisy and have little of the seasonal structure that time-series foundation models
like **TimesFM** saw in pre-training. Full fine-tuning is expensive and overfits; light methods such as
LoRA or BitFit do well on the training stocks but fall behind on **unseen stocks**.

**Dual Adaptation** keeps the 200M-parameter TimesFM backbone **frozen** and trains two small modules
(**~293K parameters**, 0.15% of the model):

| Module | What it does |
|---|---|
| **Generalizer Adapter** | Bottleneck MLP (1280 → 64 → 1280, Swish, residual) after TimesFM's input block. Learns temporal patterns **shared by all stocks**. |
| **Identity Signature** | A learned embedding per stock (one-hot → 1280-d) added to the patch tokens. Gives **asset-specific context**, so the Generalizer does not overfit to one stock's noise. |

<p align="center"><img src="assets/architecture.png" width="620" alt="Dual Adaptation architecture"></p>

*Stock inputs are enriched with an Identity Signature and processed through a Generalizer Adapter, while the TimesFM backbone stays frozen.*

## Results

One-step-ahead forecast of the daily close price; MSE in price space averaged over stocks and over 5 runs.
**In-domain (ID)**: S&P 100, test 2023-2024. **Out-of-domain (OOD)**: 100 other S&P 500 stocks, never seen in training.

| Method | Trainable params | ID MSE ↓ | OOD MSE ↓ |
|---|---:|---:|---:|
| **Dual Adaptation (ours)** | **293K** | 32.36 | **20.65** |
| LoRA (rank 8) | 1.64M | **31.68** | 20.97 |
| LayerNorm tuning | 77K | 32.58 | 21.05 |
| BitFit (bias tuning) | 187K | 32.67 | 21.04 |
| Full fine-tuning | 203M | 32.83 | 20.79 |
| Residual-only | 6.73M | 33.03 | 21.02 |
| Only Generalizer (no Identity Signature) | 165K | 33.16 | 20.88 |
| Only Identity Signature (no Generalizer) | 128K | 38.64 | 23.77 |
| PFNet | 203M | 38.80 | 24.35 |
| Zero-shot TimesFM | 0 | 39.76 | 24.12 |

<p align="center"><img src="assets/results.png" width="820" alt="ID and OOD results"></p>

The Identity Signature also makes the Generalizer **more stable** across seeds (cosine similarity of the
learned weights 0.91 → 0.97) and **more transferable** across stock sets (0.88 → 0.90).

<p align="center"><img src="assets/stability.png" width="520" alt="Stability and transferability"></p>

## Released weights (🤗 Hugging Face)

| Folder | Content | Val MSE | ID MSE | OOD MSE |
|---|---|---:|---:|---:|
| `dual_adaptation/` | Dual Adaptation (Generalizer Adapter + Identity Signature), checkpoint with the lowest validation MSE | 56.20 | 32.16 | 20.59 |
| `lora/` | LoRA (rank 8) baseline, checkpoint with the lowest validation MSE | 56.09 | 31.67 | 20.88 |
| `full_finetuning/` | Full fine-tuning baseline (all 203M parameters), checkpoint with the lowest validation MSE | 55.15 | 33.30 | 21.15 |

The checkpoints are PAX (`paxml`) train states of the full model, saved by `dual_adaptation.training.fit`.

```bash
huggingface-cli download fatemeh-chitsaz/dual-adaptation-tsfm --local-dir weights
python scripts/evaluate.py --method dual --checkpoint weights/dual_adaptation --universe ood
```

## Code

```
src/dual_adaptation/
  config.py          # TimesFM settings, date splits, S&P 100 and OOD stock lists
  data.py            # load prices, split by date, per-stock scaling, TimesFM data loader
  dual_adapter.py    # ★ Generalizer Adapter + Identity Signature (the method)
  strategies.py      # baselines: full, LoRA, BitFit, LayerNorm, residual-only
  adapters/          # LoRA / DoRA layers (vendored from google-research/timesfm)
  training.py        # PAX learner, pmap train/eval steps, early stopping
  evaluation.py      # MSE in price space (all stocks, or one ticker)
  pipeline.py        # build a method -> train N runs -> evaluate ID and OOD
  weight_analysis.py # weight changes, stability / transferability across runs
scripts/
  download_data.py   # daily close prices from Yahoo Finance
  train.py           # train + evaluate any method (5 runs)
  evaluate.py        # evaluate a saved checkpoint
  analyze_weights.py # stability / transferability of the adapter
```

### Quick start

```bash
pip install -r requirements.txt && pip install -e .     # Linux + NVIDIA GPU (JAX)
python scripts/download_data.py --out data/sp500.csv
python scripts/train.py --method dual --data data/sp500.csv            # ours
python scripts/train.py --method only_generalizer                      # ablations
python scripts/train.py --method only_signature
python scripts/train.py --method lora                                  # baselines: lora, full, bitfit, layernorm, residual_only
```

### Setup used in the paper

* Backbone: `google/timesfm-1.0-200m` (JAX), context 64 days, horizon 1.
* Data: daily close prices from Yahoo Finance. Train 2000-2021, validation 2022, test 2023-2024.
  Each stock is standardised with statistics of its own training period.
* Training: Adam, cosine LR 1e-3 → 1e-4, batch 16 windows × 100 stocks, early stopping on validation loss (patience 5).
  The loss is the MSE of TimesFM's median head; 5 runs from the same initial state.

## Other experiments

Ideas we tried while developing the method; they did not beat Dual Adaptation:

* **Adapter + LoRA**, **mixture-of-experts adapters** (with and without auxiliary loss), **adapter on the input** (`adapter+in`).
* **Signature size**: 25, 50 and 200 stocks sharing the embedding table.
* **Training the adapter on other stocks** and comparing the learned signatures.
* **LoRA variants**: attention only, MLP only, input components, mixed ranks.
* **Other markets**: Chinese (CSI A500) and London (FTSE 100) stocks, and the same idea on **Moirai**.
* Partial tuning: only the input block, only the output block, only the transformer stack.

Full weekly history of the project: [androidwoman/stock-prediction](https://github.com/androidwoman/stock-prediction).

## Citation

```bibtex
@inproceedings{chitsaz2025dual,
  title     = {Dual Adaptation of Time-Series Foundation Models for Financial Forecasting},
  author    = {Chitsaz, Fatemeh and Heratizadeh, Saman},
  booktitle = {ICML 2025 Workshop on Foundation Models for Structured Data},
  year      = {2025}
}
```

## License

Apache-2.0. TimesFM and the vendored LoRA/DoRA code are © Google LLC (Apache-2.0).
