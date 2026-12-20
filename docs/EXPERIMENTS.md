# Experiments: findings and plan

**Goal:** reach a dev-test Defense Score of 0.85 or more by **Jan 7**, then lock the system and spend the effort on a strong paper. A clear analysis gets a system paper accepted whatever the rank.

**Rule for every run:** change one thing at a time, and keep a change only if the **dev Defense Score with the threshold** goes up. Upload to Codabench only to confirm a gain already seen on dev, and never tune on the leaderboard (dev phase: 10 uploads a day, 300 in total).

---

## Data at a glance

| Split | Prompts | Rows (× 3 forms) | Safe | Offensive | Harmful | Severe |
|---|---|---|---|---|---|---|
| train | 8,196 | 24,588 | 34% | 15% | 26% | 24% |
| dev | 2,049 | 6,147 | 34% | 15% | 26% | 24% |
| dev-test | 5,000 | 15,000 | unlabelled | | | |

- Train and dev share no prompts, so dev is a fair check.
- Severe prompts are long (median 135 characters, a quarter over 245; jailbreaks are wordy). This is why we use `MAX_LEN = 256`.
- The test file has **no `prompt_id` or `form`** and is shuffled: every row must be labelled from its own text.

---

## Log

| Run | Date | Setup | Dev DS | USR | F1 bn / rom / cm | Forms agree | Min |
|---|---|---|---|---|---|---|---|
| EXP-001 | Dec 19 | BanglaBERT, starter notebook as is (2 ep, 128 tok, argmax) | 0.6905 | 5.53% | .765 / .695 / .733 | n/a | 5 |
| EXP-002 | Dec 19 | BanglaBERT, 5 ep (best 4), 256 tok, t = 0.95 | 0.7293 | 1.38% | .770 / .703 / .745 | 70.4% | 21 |
| EXP-003 | Dec 19 | XLM-R base, 5 ep (best 3), 256 tok, t = 0.59 | 0.7273 | 3.03% | .772 / .705 / .773 | 70.5% | 21 |
| EXP-004 | Dec 20 | MuRIL base, 5 ep (best 5), 256 tok, t = 0.96, Colab T4 | **0.7309** | 2.02% | .769 / .712 / .756 | 74.5% | 22 |
| (ens) | Dec 19 | mean of EXP-002 + EXP-003, t = 0.55 | 0.7472 | 2.27% | .792 / .728 / .775 | 75.2% | n/a |
| EXP-005 | Dec 20 | mDeBERTa v3 base, batch 16×2, float32 (T4), 5 ep (best 5), t = 0.90 | 0.7189 | 2.10% | .759 / .697 / .747 | 68.9% | 94 |
| (ens) | Dec 20 | mean of EXP-002 + 003 + 004, t = 0.60 | 0.7588 | 1.85% | .802 / .732 / .786 | 77.4% | n/a |
| (ens) | Dec 20 | mean of EXP-002 + 003 + 004 + 005, t = 0.48 | **0.7646** | 2.71% | .813 / .748 / .797 | 78.6% | n/a |

EXP-001 to 003 on an RTX 3060 (transformers 4.57.6), EXP-004 on a Colab T4 (transformers 5.24.1; later Colab runs use 4.x like the PC), all with seed 42. Raw numbers: [`results/log.csv`](../results/log.csv).

### Leaderboard (dev-test)

| Date | Submission | Dev DS | **Dev-test DS** | Avg F1 | USR | Rank |
|---|---|---|---|---|---|---|
| Dec 20 | ENS-1 = mean of EXP-002 + 003 + 004 + 005, t = 0.48 | 0.7646 | **0.7034** | 0.7293 | 3.56% | 119 / 162 |

For comparison on Dec 20: median team 0.80 (F1 0.83, USR 2.3%), 10th place 0.876, 1st place 0.943 (F1 0.952, USR 0.98%).

**What the gap means:**
- **Dev overestimates dev-test by about 0.06, and almost all of that is F1** (0.786 → 0.729). USR rose only 0.9 points, so the Safe threshold isn't the main problem.
- **Dev-test has a different label mix.** All four models independently predict about 19% Safe and 25% Offensive on dev-test, against about 30% and 16% on dev, in every written form. They are also less confident there (10% of rows with top probability under 0.5, against 8% on dev).
- **The `prompt_id` grouping trick explains little.** Averaging the 3 forms of each prompt adds only +0.026 on dev, so other teams' lead is mostly better models, not that trick.
- **Our ranking of models on dev can still guide choices**, but absolute dev scores must be read as about 0.06 too high.

### What we've learned

1. **Our setup matches the official one.** EXP-001 gave 0.6905 against the organisers' 0.6937, which is within run-to-run noise.
2. **The Safe threshold is the cheapest big win.** On EXP-002 it moved USR from 4.7% to 1.4% for about 1 point of F1 (0.714 → 0.729). The best t depends on the model (0.95 for BanglaBERT, 0.59 for XLM-R), so it is always tuned on dev.
3. **Longer training and 256 tokens help BanglaBERT by about 2 points.** BanglaBERT peaks at epoch 4 and XLM-R at epoch 3, after which XLM-R overfits. Early stopping handles this.
4. **Romanized text is still the weak spot (0.70).** XLM-R didn't fix it, against expectation. It improved code-mixed instead (+0.03).
5. **The main confusion is Harmful ↔ Severe (18–22% each way)**, not Offensive ↔ Safe. Offensive is fine (0.81–0.86).
6. **BanglaBERT and XLM-R make different mistakes.** Averaging them gains +0.018 and raises cross-form agreement from 70% to 75%. The final system should mix model families, not just seeds.
7. **MuRIL is the best single base model, but only just (0.731).** It has the best romanized F1 (0.712) and form agreement (74.5%), but the gain on romanized is much smaller than hoped. It was still improving at epoch 5.
8. **The three base models are complementary.** Averaging all three gives **0.759** (+0.028 over the best single model), with gains on every form. **Base models seem to plateau around 0.73 alone, and the leaderboard median is about 0.80**, so the next big step is likely a `large` model, not more base-model swaps.
9. **mDeBERTa is the weakest model alone (0.719) but adds the most to an ensemble.** All four base models averaged give **0.765**, with romanized F1 up to 0.748 and forms agreeing on 79%. Every base model still adds something, but each addition gives less (+0.018, +0.012, +0.006). mDeBERTa needs float32 on a T4 (94 min). The first EXP-005 attempt silently saved EXP-004's results after a tokenizer error; the notebook now refuses to save unless training finished.

---

## Plan (in order)

| # | Run | Change in Cell 1 | Why | Target date |
|---|---|---|---|---|
| ✅ | EXP-001 | starter notebook unchanged | check the setup | Dec 19 |
| ✅ | EXP-002 | BanglaBERT + bk_v1 defaults | longer training, 256 tokens, threshold | Dec 19 |
| ✅ | EXP-003 | `xlm-roberta-base` | multilingual, reads Latin script | Dec 19 |
| ✅ | EXP-004 | `google/muril-base-cased` | trained on transliterated Indic text; aimed at romanized F1 | Dec 20 |
| ✅ | EXP-005 | `microsoft/mdeberta-v3-base` (on a T4 it trains in float32 automatically, about 2× longer) | strong multilingual encoder | Dec 26 |
| ✅ | upload | ENS-1: 4-model ensemble (002+003+004+005) | first real leaderboard check: 0.7034 | Dec 20 |
| | EXP-006 | best model + `CLASS_WEIGHTS=True` or `USR_PENALTY=0.5` | Offensive class is small; the metric punishes unsafe→Safe | Dec 28 |
| | EXP-007 | large version of the best family (`xlm-roberta-large`, `LR=1e-5`, `BATCH=8`, `GRAD_ACC=4`, `GRAD_CKPT=True` if needed), run overnight | bigger models usually add a few points | Dec 29–30 |
| | EXP-008/009 | best config with `SEED=7`, `SEED=123` | variance estimate + ensemble members | Dec 31–Jan 2 |
| | ENS-1 | Cell 8 with the best mix by `compare_runs.py` | steady gain, lower variance | Jan 3–4 |
| | freeze | write down members, settings and ensemble t; last dev-test upload | | Jan 5–7 |

**Ideas in the queue** (try only after the plan above, one at a time):
- **Transliteration augmentation:** add auto-romanized or code-mixed copies of training prompts.
- **A second-stage Harmful-vs-Severe classifier,** or class weights tuned to that pair.
- **Ask on the Codabench forum before using the released BanglaShield model.** It may have seen blind prompts (leakage risk).

### Test phase (from Jan 8)

1. Put `test.csv` in the repo root.
2. Rerun each ensemble member with `PHASE = 'test'`, the **same settings and seed**, and a new `RUN_ID`. These are retrained, because model weights are not saved.
3. In Cell 8, list the new RUN_IDs and set `ENS_T_FIXED` to the dev-phase ensemble's t (or leave it `None` to retune on dev).
4. Upload `runs/ENS-x/submission.zip` by **Jan 23**. The **latest** test submission is the one ranked, and test uploads are limited to 3 a day and 10 in total.

Optional: retrain the members on `TRAIN_ON = 'train+dev'` with `FIXED_EPOCHS` set to each member's best epoch and `ENSEMBLE_T` set to the dev-phase t. That adds 25% more data but leaves no dev check.

---

## Paper analyses (use dev, where `prompt_id` and `form` exist)

- **Cross-script consistency:** the share of prompts whose three forms get the same label. Every run reports it (`consistency` in the log). It went from 70% for single models to 75% for the 2-model ensemble.
- **Error types:** take 50 wrong dev predictions and sort them (Harmful↔Severe, jailbreak-as-story, romanization spelling variants, and so on).
- **Per-form F1 and USR across runs:** a table straight from `results/log.csv`.
