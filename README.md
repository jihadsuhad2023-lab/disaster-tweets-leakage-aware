# Beyond Leaderboard Gains: leakage- and label-noise-aware re-evaluation of disaster tweet classifiers

Code, derived data and results for the paper:

> **Beyond Leaderboard Gains: A Leakage- and Label-Noise-Aware Re-evaluation of Disaster Tweet Classifiers and Large Language Models.**
> [Paper authors]. Manuscript under review, 2026.

Code: Suhad Hatim Jihad (University of Babylon).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25104185.svg)](https://doi.org/10.5281/zenodo.25104185)
## What this repository contains

The Kaggle *Natural Language Processing with Disaster Tweets* benchmark contains exact duplicates, near-duplicates, conflicting labels and a substantial share of wrong labels. This repository has the full pipeline we used to measure how much these problems change reported scores, and to re-evaluate lexical models, fine-tuned encoders, fusion models, a stacked ensemble, open LLMs and the LACE encoder on identical group-aware folds.

| Notebook | What it does | Hardware | Paper sections |
|---|---|---|---|
| `NB1_data_audit_and_folds.ipynb` | Cleaning, exact and near-duplicate grouping, label-conflict resolution, stratified group folds (5 folds × 3 repetitions) for protocols P1/P2/P3, external corpora | CPU | 3.3–3.5 |
| `NB2_branches_gpu.ipynb` | Lexical model (A), four encoders (B), gated hybrid and fusion ablations (C) | GPU (≥ 12 GB) | 3.6–3.8 |
| `NB3_LLM_baselines_kaggle.ipynb` | Llama-3.1-8B and Qwen2.5-7B: zero-shot, 8-shot, QLoRA; transfer scoring | Kaggle T4 × 2 | 3.6.3 |
| `NB2b_LACE_gpu.ipynb` | LACE and its ablations (needs NB3's zero-shot scores) | GPU | 3.7.3 |
| `NB4_stats_calibration_audit.ipynb` | Stacking, calibration, bootstrap CIs, McNemar/DeLong/Holm, protocol inflation, transfer, confident learning, label audit, figures | CPU | 3.9–3.13, 4 |
| `NB5_explanations_gpu.ipynb` | Permutation importance, Integrated Gradients, ERASER | GPU | 3.14, 4.9 |

Run them in the order **NB1 → NB2 → NB3 → NB2b → NB4 → NB5**. Each notebook reads the previous outputs from `outputs/` and writes its own `outputs/nbX_outputs/` folder. Paths are relative to the repository root and can be changed with environment variables (for example `NB2_NB1_DIR`), listed in the configuration cell of each notebook.

## Data

Tweet text is **not** redistributed. Download the corpora from their sources and place them in `data/raw/`:

| Corpus | Source | Folder |
|---|---|---|
| Kaggle Disaster Tweets | <https://www.kaggle.com/competitions/nlp-getting-started/data> | `data/raw/nlp-getting-started/` (`train.csv`, `test.csv`) |
| CrisisLexT26 | <https://crisislex.org/data-collections.html#CrisisLexT26> | `data/raw/CrisisLexT26/` |
| HumAID | <https://crisisnlp.qcri.org/humaid_dataset> (or `QCRI/HumAID-all` on Hugging Face) | `data/raw/HumAID/` |

`data/release/` holds the derived files that let others reuse our evaluation without re-running NB1 (IDs only):

| File | Content |
|---|---|
| `kaggle_train_labels_and_groups.csv` | Every Kaggle training tweet ID with its original label, resolved label, exact-duplicate group and membership of the common subset |
| `kaggle_dedup_groups.csv` | One row per de-duplicated tweet: representative ID, resolved label, near-duplicate groups at τ = 0.70/0.80/0.90 |
| `folds_P1.csv`, `folds_P2.csv`, `folds_P3.csv` | Outer folds and inner-validation flags for the three protocols and three repetitions |
| `audit_sample_300.csv` | The 300 audited tweets: stratum, original label, both annotators' labels, adjudicated label, error category, model probabilities |
| `oof_logits_all_models.csv.gz` | Out-of-fold logits of every model, protocol, repetition and fold |

They are produced from the notebook outputs by `python tools/export_release_data.py`.

## Main results (protocol P3, mean ± SD over 15 folds)

| Model | F1 | AUC |
|---|---|---|
| Lexical (TF-IDF + LR) | 0.743 | 0.862 |
| CrisisTransformers | 0.786 | 0.889 |
| Gated hybrid (BERTweet + metadata + keyword) | 0.782 | 0.883 |
| LACE | 0.787 | 0.894 |
| Stack (A + B + C) | 0.792 | 0.896 |
| Llama-3.1-8B zero-shot | 0.699 | 0.830 |
| Llama-3.1-8B QLoRA (5 folds) | 0.793 | 0.900 |

Kaggle public leaderboard (stack, refitted on all labelled tweets): F1 = 0.847. This number is not comparable with the cross-validated scores, because 19.4% of the test tweets near-duplicate a training tweet.

All tables are in `results/tables/` (`nb4_tables.xlsx`, `nb5_tables.xlsx`) and the figures in `results/figures/`.

## Environment

```bash
pip install -r requirements.txt
```

NB3 runs on Kaggle (T4 × 2). Llama-3.1-8B is a gated model: accept its licence on Hugging Face and store a read token as a Kaggle secret named `HF_TOKEN`. Never write the token in the notebook.

## Citation

If you use this code or the derived data, please cite the paper and this archive (see `CITATION.cff`).

## Licence

* Code: MIT (`LICENSE`).
* Derived data in `data/release/` and results in `results/`: CC BY-NC-SA 4.0 (`LICENSE-DATA.md`). The original corpora keep their own licences and terms of use.
