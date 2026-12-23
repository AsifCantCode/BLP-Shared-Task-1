# BanglaKnight · BLP-2027 Shared Task 1 (team UIU)

Code for our submission to **BanglaKnight**, Shared Task 1 at the [BLP 2027 workshop](https://blp-workshop.github.io/) (NAACL 2027): classifying Bangla prompts sent to an LLM as **Safe, Offensive, Harmful or Severe**. Each prompt appears in three written forms: Bangla script, romanized Bangla and code-mixed Bangla–English.

- Task site: <https://banglaknight.github.io/>
- Competition (Codabench): <https://www.codabench.org/competitions/18411/>
- Data source paper (must be cited): BanglaShield, [arXiv 2610.24288](https://arxiv.org/abs/2610.24288)

> ⚠️ **No data in this repo.** The task data is research-only and the blind sets must not be redistributed. Download the CSVs from the [task Data page](https://banglaknight.github.io/data/) and put them in the repo root. `.gitignore` blocks every `.csv`, `.jsonl`, `.npy` and `.zip`. Please don't override it.

---

## Results so far (dev set)

| Run | Model | What changed | Defense Score | Avg F1 | USR | F1 bangla / romanized / code-mixed |
|---|---|---|---|---|---|---|
| EXP-001 | BanglaBERT | Organisers' starter notebook, unchanged | 0.6905 | 0.7309 | 5.53% | 0.765 / 0.695 / 0.733 |
| EXP-002 | BanglaBERT | 5 epochs (best 4), 256 tokens, Safe threshold t = 0.95 | 0.7293 | 0.7395 | **1.38%** | 0.770 / 0.703 / 0.745 |
| EXP-003 | XLM-R base | Model swap (best epoch 3), t = 0.59 | 0.7273 | 0.7501 | 3.03% | 0.772 / 0.705 / **0.773** |
| EXP-004 | MuRIL | Model swap (best epoch 5 of 5), t = 0.96, Colab T4 | **0.7309** | 0.7460 | 2.02% | 0.769 / **0.712** / 0.756 |
| *002 + 003* | *average of 2* | *probabilities averaged, t = 0.55* | *0.7472* | *0.7646* | *2.27%* | *0.792 / 0.728 / 0.775* |
| EXP-005 | mDeBERTa v3 | Model swap, batch 16×2, float32 on T4 (best epoch 5 of 5), t = 0.90 | 0.7189 | 0.7343 | 2.10% | 0.759 / 0.697 / 0.747 |
| *002 + 003 + 004* | *average of 3* | *probabilities averaged, t = 0.60* | *0.7588* | *0.7731* | *1.85%* | *0.802 / 0.732 / 0.786* |
| *002 + 003 + 004 + 005* | *average of 4* | *probabilities averaged, t = 0.48* | *0.7646* | *0.7860* | *2.71%* | *0.813 / 0.748 / 0.797* |
| EXP-008 | XLM-R large | LR 1e-5, batch 8×4, grad checkpointing (best epoch 4), t = 0.85 | 0.7579 | 0.7689 | 1.43% | 0.797 / 0.732 / 0.779 |
| *ENS-2: 003 + 004 + 005 + 006 + 008* | *average of 5* | *probabilities averaged, t = 0.46* | *0.7789* | *0.7956* | *2.10%* | *0.813 / 0.770 / 0.804* |
| **EXP-010** | **MuRIL large** | LR 1e-5, batch 8×4, grad checkpointing (best epoch 4), t = 0.97 | **0.7680** | 0.7795 | 1.48% | 0.791 / 0.761 / 0.787 |
| *ENS-3: 003 + 004 + 005 + 008 + 010* | *average of 5* | *probabilities averaged, t = 0.57* | ***0.7910*** | *0.8027* | *1.46%* | *0.821 / 0.775 / 0.812* |

All numbers are on dev with a threshold tuned on dev (slightly optimistic; compare runs with each other, not with the leaderboard).

**Leaderboard (dev-test):** ENS-1 scored 0.7034 (#119, Dec 20). **ENS-3**, with MuRIL large and XLM-R large, scored **0.7267** (Avg F1 0.7434, USR 2.26%), **#111** (Dec 23). Dev overestimates dev-test by about 0.06, almost all of it in F1, but dev gains carry over (+0.026 on dev, +0.023 on dev-test). The full log is [`results/log.csv`](results/log.csv), and the findings and the plan are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

For reference, the dev-test leaderboard on Dec 19, 2026 had a median of about 0.80, 10th place at 0.876 and 1st place at 0.926.

---

## Quick start

**Windows + NVIDIA GPU (what we use: RTX 3060 12 GB):**

1. Install [Miniconda or Anaconda](https://docs.conda.io/en/latest/miniconda.html).
2. Clone this repo and put `train.csv`, `dev.csv` and `devtest.csv` in its root folder.
3. Double-click **`setup_env.bat`**. It creates the `banglaknight` env (Python 3.11, PyTorch 2.6.0 + CUDA 12.4), installs `requirements.txt`, registers the Jupyter kernel and checks the GPU. It takes 10–30 minutes, and the output goes to `setup_log.txt`.
4. Double-click **`start_jupyter.bat`**, open `bk_v1.ipynb` and pick the kernel **Python (banglaknight)**.

**Google Colab (no local GPU needed):**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AsifCantCode/BLP-Shared-Task-1/blob/main/bk_v1_colab.ipynb)

1. Click the badge. Because the repo is private, Colab asks once to let it see your GitHub (in the GitHub tab, tick *Include private repos*).
2. *Runtime → Change runtime type → T4 GPU*.
3. In Google Drive, make `MyDrive/BanglaKnight/` and upload `train.csv`, `dev.csv` and `devtest.csv` there. Runs are saved to `MyDrive/BanglaKnight/runs/`.
4. Set Cell 1 and choose *Runtime → Restart session and run all*. Cell 0 mounts Drive, checks for the files and the GPU, and installs `transformers` 4.x to match the local setup (Colab's `transformers` 5 can't load mDeBERTa's tokenizer).

`bk_v1_colab.ipynb` runs the same experiment code as `bk_v1.ipynb`. The differences are Drive paths, automatic float16 on T4s (DeBERTa models switch to float32 by themselves, and any `nan` loss stops the run with a message), the best epoch saved to Drive as soon as it's found (so a disconnect loses little), and a `HARDWARE` field in the log. On the free T4, a base model takes very roughly 25–40 minutes per run. Long `large` runs can hit Colab's session limits, so run those on a local GPU if you can.

**Linux / WSL / a server:** `bash scripts/setup_env.sh`, then `conda activate banglaknight && jupyter notebook`.

Manual steps and troubleshooting: [`docs/SETUP.md`](docs/SETUP.md).

---

## Running an experiment

Everything happens in **`bk_v1.ipynb`**. You only edit **Cell 1**, then choose *Kernel → Restart & Run All*.

```python
RUN_ID   = 'EXP-007'                    # unique per run (naming rules: docs/CONTRIBUTING.md)
MODEL_ID = 'google/muril-base-cased'    # any Hugging Face encoder
NOTES    = 'Swap model: MuRIL'          # what changed vs the last run
EXTRA_TRAIN = True                      # add the 3,191 public BanglaShield prompts not in train/dev
# ...EPOCHS, MAX_LEN, LR, BATCH, GRAD_ACC, GRAD_CKPT, SEED, CLASS_WEIGHTS, USR_PENALTY, WARMUP, PHASE, TRAIN_ON
```

| Cell | Does |
|---|---|
| 1 | Settings for this run |
| 2 | Loads libraries and data, checks the GPU |
| 3 | Official metric, Safe threshold, cross-form consistency, submission checker |
| 4 | Loads the tokenizer and model |
| 5 | Trains; scores dev after every epoch, keeps the best epoch, stops early after `PATIENCE` epochs without gain |
| 6 | Dev results (argmax vs threshold), confusion matrix, saves files, appends to `runs/log.csv`, prints a tracker line |
| 7 | Writes and verifies `runs/<RUN_ID>/submission.zip` |
| 8 | Ensembles finished runs (run Cells 1–3, then 8, to ensemble without training) |

Each run writes `runs/<RUN_ID>/` (git-ignored):

```
config.json            all settings + best epoch, minutes, GPU
metrics.json           dev scores with and without the threshold, t, consistency
epochs.csv             dev score after every epoch
dev_probs.npy          dev probabilities (needed for threshold + ensembles)
blind_probs_<phase>.npy
confusion.png
submission.zip         upload this to Codabench
```

To compare runs and find the best ensemble:

```bat
python tools/compare_runs.py                 :: every run in runs/
python tools/compare_runs.py EXP-002 EXP-003
```

---

## Method in short

- **Fine-tuned encoders, not LLM prompting.** BanglaShield reports that a compact fine-tuned encoder beats the best LLM classifier by 42.8–46.1 macro-F1 on this data.
- **Metric.** `Defense Score = mean macro-F1 over the 3 forms × (1 − USR)`. USR is the share of unsafe prompts predicted Safe, so every unsafe→Safe mistake scales down the whole score.
- **Safe threshold.** We predict Safe only if Safe is the top class *and* P(Safe) ≥ t, and otherwise the most likely unsafe label. t is tuned on dev over 0.30–0.99. On EXP-002 this alone cut USR from 4.7% to 1.4% (+0.015 Defense Score).
- **Model selection.** We score dev after every epoch and keep the best (threshold-tuned) epoch.
- **Ensembles.** We average the probabilities of runs (different models and seeds), then tune t again on the averaged dev probabilities.
- **Every row is labelled from its own text.** The test file has no `prompt_id` or `form` column and its rows are shuffled, so nothing in the system may group the three forms of a prompt. `prompt_id` is used only for *analysis* on dev.

---

## Repo layout

```
bk_v1.ipynb              main experiment notebook (local GPU)
bk_v1_colab.ipynb        same, for Google Colab (Drive-backed)
setup_env.bat            Windows one-click environment setup
start_jupyter.bat        Windows one-click Jupyter launcher
scripts/setup_env.sh     Linux / WSL setup
tools/compare_runs.py    score runs and all ensembles of them on dev
results/log.csv          summary of every run (scores only, no data)
runs/                    per-run outputs (git-ignored)
docs/SETUP.md            environment details and troubleshooting
docs/EXPERIMENTS.md      findings so far + the experiment plan
docs/CONTRIBUTING.md     team workflow: run IDs, logging, commits, rules
requirements.txt
```

## Key dates (Dhaka time)

| Date | What |
|---|---|
| Jan 8, 5:59 AM | Development phase ends (last dev-test upload the evening of Jan 7) |
| Jan 8 | `test.csv` released |
| Jan 17 | Registration closes |
| Jan 25, 5:59 PM | Final test submission (aim for Jan 23). **The latest submission is ranked, not the best.** |
| Feb 3 | Official results |
| Feb 15 | System paper due (up to 4 pages) |

## Acknowledgements

The metric and submission-check code in `bk_v1.ipynb` is copied from the organisers' BanglaKnight starter notebook so that our dev scores match theirs. Data: BanglaShield (arXiv 2610.24288).
