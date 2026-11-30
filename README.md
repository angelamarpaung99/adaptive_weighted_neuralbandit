# Adaptive Weighted NeuralBandit (AW-NB)

COMS4726W — Deep Learning for Data Science, Columbia University

**Authors:** Angela Marpaung and Nattanan Areerak

## Overview

This project reproduces and extends *A Neural Networks Committee for the Contextual Bandit Problem* (Allesiardo et al., 2014). We study two contributions:

- **W-NB (Weighted greedy):** reliability-weighted aggregation of the NeuralBandit2 committee with greedy action selection.
- **AW-NB (Greedy + drift):** W-NB with Page–Hinkley drift detection and selective output-layer resetting.

## Repository contents

| File / directory | Role |
|---|---|
| `adaptive_weighted_neuralbandit.ipynb` | Primary research notebook |
| `adaptive_weighted_neuralbandit.py` | Executable script (same protocol as the notebook) |
| `requirements.txt` | Python dependencies |
| `t5_runs/S1_paper_final_v1/` | Original paper caches, tables, and figures |
| `covtype.data.gz` | Optional local Covertype fallback (not shipped) |

## Installation

```bash
cd NeuralBandit_Plus
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists packages imported by the experiment code (`numpy`, `pandas`, `matplotlib`, `joblib`, `ucimlrepo`) without invented version pins. The paper run recorded `numpy==2.0.2` in `t5_runs/S1_paper_final_v1/hardware.json`. For the notebook, also install Jupyter (`pip install jupyter ipykernel`), then:

```bash
jupyter notebook adaptive_weighted_neuralbandit.ipynb
```

## Dataset preparation

Experiments use the [UCI Forest Covertype](https://archive.ics.uci.edu/dataset/31/covertype) dataset (`ucimlrepo` id 31).

1. Preferred: allow `ucimlrepo` to download Covertype on first run (network required).
2. Fallback: place `covtype.data.gz` from the UCI Covertype page in this directory. If the UCI fetch fails, the code loads that file automatically.

Preprocessing matches the source paper: 10 continuous features → 5 equal-frequency bins each (50 columns) plus 44 binary wilderness/soil columns → **94 binary features**. Rows are shuffled once with seed `0`.

## Experiment configuration

Primary setting **S1** (abrupt label-rotation drift):

- Horizon `T = 1,500,000`
- Drift every `500,000` rounds
- Seeds `0–4`
- Run tag `paper_final_v1`
- Results directory: `t5_runs/S1_paper_final_v1/`

**Seven primary methods**

| Cache key | Display name |
|---|---|
| NB1 | NeuralBandit1 |
| NB2 | NeuralBandit2 |
| NB3 | NeuralBandit3 |
| LinUCB | LinUCB |
| Weighted greedy | W-NB |
| NB2 + ours | NB2 + PH |
| Greedy + drift | AW-NB |

**Component ablations**

- Weighted greedy vs NB2
- NB2 + ours vs NB2
- Greedy + drift vs Weighted greedy
- Greedy + drift vs NB2 + ours

Optional scenarios in code: `S2` (no drift), `S3` (shorter development run).

## Smoke test

Smoke tests use a short horizon and write to a **separate** directory so they cannot overwrite paper caches:

```bash
# Script
python adaptive_weighted_neuralbandit.py --smoke --run-tag submission_check_v1

# Notebook: set in the experiment-settings cell
#   SCENARIO = "S1"
#   T5_SMOKE = True
#   RUN_TAG = "submission_check_v1"   # any tag other than reuse-only workflows
```

Smoke output path pattern: `t5_runs/<SCENARIO>_<RUN_TAG>_smoke/`  
Paper path (unchanged): `t5_runs/S1_paper_final_v1/`

## Reproducing the paper results

**Reload existing caches (no full retraining):**

1. Confirm `t5_runs/S1_paper_final_v1/` is present (shipped with this repo).
2. Notebook: `SCENARIO = "S1"`, `T5_SMOKE = False`, `RUN_TAG = "paper_final_v1"`, then run all cells.
3. Script:

```bash
python adaptive_weighted_neuralbandit.py --scenario S1 --run-tag paper_final_v1
```

Completed method/seed `.npz` files are reused. Only missing caches are trained. A full S1 retrain from scratch is multi-hour / multi-core.

**Do not** point a smoke run at `paper_final_v1` without `--smoke` / `T5_SMOKE=True` if you intend only a short test—the smoke flag appends `_smoke` to the directory name. Changing algorithm code, seeds, or preprocessing invalidates comparability with the reported tables.

## Main results

Reported from `t5_runs/S1_paper_final_v1/` (S1, five seeds). Final accuracy is the last 100,000 rounds.

| Method | Overall accuracy | Final accuracy |
|---|---:|---:|
| NB1 | 63.12% | 60.52% |
| NB2 | 71.17% | 72.86% |
| NB3 | 72.16% | 75.22% |
| LinUCB | 46.46% | 52.69% |
| W-NB | 75.91% | 78.53% |
| NB2 + PH | 72.83% | 75.06% |
| AW-NB | 76.72% | 79.62% |

AW-NB reduces cumulative regret by 19.27% relative to NB2 in this evaluation.

## Outputs

Each run directory may contain:

- `*_s{seed}.npz` — per-method reward and alarm traces
- `per_seed.csv`, `summary.csv`
- `paper_table1_performance.csv`, `paper_table2_drift.csv`, `paper_table3_ablation.csv`
- `paper_accuracy.{pdf,png}`, `paper_drift_recovery.{pdf,png}`, `paper_cumulative_regret.{pdf,png}`

## Limitations

Experiments use simulated label-rotation drift. Greedy selection does not guarantee exploration. Reliability weights use feedback only for played actions. Ablations compare complete policies rather than every isolated design knob.

## Reference

Allesiardo, R., Féraud, R., and Bouneffouf, D. (2014). *A Neural Networks Committee for the Contextual Bandit Problem*.
