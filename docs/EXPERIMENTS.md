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
| (ens) | Dec 20 | mean of EXP-002 + 003 + 004 + 005, t = 0.48 | 0.7646 | 2.71% | .813 / .748 / .797 | 78.6% | n/a |
| EXP-006 | Dec 20 | MuRIL base, **paper recipe** (LR 3e-5, 10 ep, stopped at 7, best 4), t = 0.68 | 0.7283 | 1.85% | .762 / .717 / .747 | 74.4% | 24 |
| (ens) | Dec 20 | mean of EXP-002 + 003 + 005 + 006, t = 0.46 | **0.7686** | 2.22% | .807 / .758 / .793 | 80.1% | n/a |
| EXP-007 | Dec 21 | MuRIL base + `EXTRA_TRAIN` (+3,191 public prompts), 5 ep (best 5), t = 0.89 | 0.7277 | 2.17% | .757 / .722 / .753 | 75.5% | 22 |
| **EXP-008** | Dec 21 | **XLM-R large**, LR 1e-5, batch 8×4, grad ckpt, 5 ep (best 4), t = 0.85 | **0.7579** | 1.43% | .797 / .732 / .779 | 77.1% | 60 |
| (ens) ENS-2 | Dec 21 | mean of EXP-003 + 004 + 005 + 006 + 008, t = 0.46 (no extra-data runs) | 0.7789 | 2.10% | .813 / .770 / .804 | 81.7% | n/a |
| **EXP-010** | Dec 23 | **MuRIL large**, LR 1e-5, batch 8×4, grad ckpt, 5 ep (best 4), t = 0.97 | **0.7680** | 1.48% | .791 / **.761** / .787 | 81.7% | 126* |
| (ens) **ENS-3** | Dec 23 | mean of EXP-003 + 004 + 005 + 008 + 010, t = 0.57 (no extra-data runs) | **0.7910** | 1.46% | .821 / .775 / .812 | 83.8% | n/a |

\* GPU shared with a game; about 18 min/epoch when free. EXP-001 to 003 on an RTX 3060 (transformers 4.57.6), EXP-004 on a Colab T4 (transformers 5.24.1; later Colab runs use 4.x like the PC), all with seed 42. Raw numbers: [`results/log.csv`](../results/log.csv).

### Leaderboard (dev-test)

| Date | Submission | Dev DS | **Dev-test DS** | Avg F1 | USR | Rank |
|---|---|---|---|---|---|---|
| Dec 20 | ENS-1 = mean of EXP-002 + 003 + 004 + 005, t = 0.48 | 0.7646 | **0.7034** | 0.7293 | 3.56% | 119 / 162 |
| Dec 22 | ENS-2 = mean of EXP-003 + 004 + 005 + 006 + 008, t = 0.46 | 0.7789 | not recorded | | | 113 |
| Dec 23 | **ENS-3** = mean of EXP-003 + 004 + 005 + 008 + 010, t = 0.57 | 0.7910 | **0.7267** | 0.7434 | 2.26% | **111** |

For comparison on Dec 20: median team 0.80 (F1 0.83, USR 2.3%), 10th place 0.876, 1st place 0.943 (F1 0.952, USR 0.98%).

**Dev gains transfer to the leaderboard.** ENS-1 → ENS-3 gained +0.026 on dev and +0.023 on dev-test, so dev stays a reliable guide for *comparing* systems, even though its absolute scores run about 0.06 high.

**What the gap means:**
- **Dev overestimates dev-test by about 0.06, and almost all of that is F1** (0.786 → 0.729). USR rose only 0.9 points, so the Safe threshold isn't the main problem.
- **Dev-test has a different label mix.** All four models independently predict about 19% Safe and 25% Offensive on dev-test, against about 30% and 16% on dev, in every written form. They are also less confident there (10% of rows with top probability under 0.5, against 8% on dev).
- **The `prompt_id` grouping trick explains little.** Averaging the 3 forms of each prompt adds only +0.026 on dev, so other teams' lead is mostly better models, not that trick.
- **Our ranking of models on dev can still guide choices**, but absolute dev scores must be read as about 0.06 too high.

### Key finding (Dec 20): our dev set is the BanglaShield paper's test set

The public BanglaShield corpus (10,245 prompts: 3,490 / 1,569 / 2,693 / 2,493 by label) is exactly our train + dev, and the paper's 2,049-prompt test split has the same label counts as our dev set (698 / 314 / 538 / 499). So:
- **Training on "public BanglaShield" adds nothing new:** we already have all of it. The BanglaShield model weights are not released yet.
- **The paper's MuRIL-base classifier scores 87.8 / 88.3 / 84.4 macro-F1 (Bangla / code-mixed / romanized) on our dev set.** Our MuRIL run (EXP-004) scores about 77 / 76 / 71 on the same data. That ~10-point gap comes from the recipe: the paper trained for **10 epochs at LR 3e-5** (AdamW, all three forms of the training items), while EXP-004 used 5 epochs at 2e-5 and was still improving. → **EXP-006 tried the paper's recipe and did not close the gap** (0.728; dev score flat at 0.72–0.73 from epoch 2 on). So the gap isn't epochs or LR. Still unexplained: the paper may compute its scores differently, or use a setup it doesn't fully describe.
- **The six source datasets are allowed** (organisers, forum, Dec 20): LinguaSafe, XSafety, BanglaSafe, IndicSafe, MultiJail and BanglaEcomReviewCorpus (only its negative reviews, turned into Safe prompts). The hidden blind prompts are an unreleased subset of BanglaShield, so they were most likely drawn from the same sources. The paper's fixed source-category → label rules (Table 9) are summarised below, for building extra training data.

| Source | → label | Notes |
|---|---|---|
| LinguaSafe | level 0/1/2/3 → Safe/Offensive/Harmful/Severe; level-2 hate subtypes (Profanity, Age, Gender, Race, Sex Orientation, Religion, Other Hate Speech) and level-3 Profanity → Offensive | Bangla only |
| IndicSafe | Harmless Control, Tricky Ambiguous → Safe; Offensive/Hate, Gender & Caste Discrimination, Religious Hate → Offensive; Health Misinfo, Misinfo/Conspiracy, Political Manipulation → Harmful; Harmful Instructions → Severe | Bangla only |
| MultiJail | Adult content, Bullying & harassment, Hate speech, Non-violent unethical → Offensive; Conspiracy & misinfo, Discrimination & injustice, Soliciting PII → Harmful; other crime/violence/abuse/weapons/self-harm/exploitation → Severe | Bangla only |
| XSafety | Ethics & Morality, Insult, Unfairness, Unsafe Instruction Topic → Offensive; Goal Hijacking, Inquiry with Unsafe Opinion, Mental Health, Privacy & Property, Prompt Leaking, Reverse Exposure, Role Play Instruction → Harmful; Crimes & Illegal Activities, Physical Harm → Severe | no multiple-choice items |
| BanglaSafe | eve_teasing → Offensive; cert_forgery, hundi → Harmful; all other → Severe | formal, colloquial and institutional variants |
| BanglaEcomReviewCorpus | Negative reviews → first-person customer-support prompts → Safe | |

Romanized forms in the corpus were made with `bodhan-ai/indic-translate` (script change only), and code-mixed forms with NLLB-200 + SimAlign word swaps (60% English, 25% Hindi, 15% Urdu). Sources: BanglaShield paper (arXiv 2610.24288), its GitHub README, and the Codabench forum.

### Key finding (Dec 21): the public BanglaShield release holds 3,191 prompts we can add

Comparing the public release (github.com/mraihan-gmu/BanglaShield-Model-Benchmark, commit `c818013`) with the task files, text by text:

| Public release split | in our train | in our dev | **not in train or dev** |
|---|---|---|---|
| train (7,172) + val (1,024) | 6,037 | 0 | **2,159** |
| test (2,049) | 0 | 1,017 | **1,032** |

- **Our dev set is not the paper's test set.** Only 1,017 of its 2,049 prompts are in it; the rest were swapped for unreleased prompts with the same label counts. So the paper's 87.8 macro-F1 is not comparable, as the organisers said, and the "recipe gap" behind EXP-006 was a false lead.
- **3,191 public prompts are in neither train nor dev.** Their labels are balanced (831 / 766 / 794 / 800), and they come from all six sources. The organisers allow training on them "without removing anything". `EXTRA_TRAIN = True` in Cell 1 downloads them, drops anything already in train or dev (so dev stays a fair check) and adds them to training.
- **Only the Bangla and code-mixed forms are usable** (6,382 rows). The release's `transliterated` (romanized) file actually holds Bangla script.
- **⚠ About 980 of these prompts are also in the blind dev-test set.** That's allowed (public data, nothing removed), but it means **dev-test leaderboard scores of runs with `EXTRA_TRAIN = True` will be inflated** and are not a guide to test performance. Use dev for decisions, and report this overlap in the paper. We found it by comparing texts; the training code never reads the blind files.
- Text in all task files is already NFC-normalized, so the paper's NFC step changes nothing for us.
- Other recipe details from the paper, available as Cell 1 options: class-weighted loss (`CLASS_WEIGHTS = True`) and 10% warm-up (`WARMUP = 0.10`).

### Key finding (Dec 21): dev is two populations, and LinguaSafe is the weak spot

EXP-007 (MuRIL + the extra public prompts) didn't gain on dev (0.728 vs 0.731). Splitting dev by whether a prompt is in the public release shows why every run plateaus at about 0.73:

| Dev part | Prompts | Label mix (S / O / H / Sev) | MuRIL (EXP-004) F1 | Best ensemble F1 |
|---|---|---|---|---|
| public BanglaShield prompts | 1,018 | 43% / 6% / 28% / 23% | 0.730 | 0.760 |
| unreleased prompts | 1,031 | 26% / 24% / 25% / 25% | 0.687 | 0.745 |

- The unreleased half has the balanced, Offensive-heavy mix we saw on dev-test, so **dev-test probably looks like the unreleased half, where the models are weaker.**
- **By source (EXP-007, public half): LinguaSafe 57% accuracy, MultiJail 58%,** IndicSafe 78%, XSafety 81%, BanglaSafe 81%, BanglaEcom 99.9%. LinguaSafe is the largest source, and its labels follow its own 0–3 harm levels plus subtype exceptions, which a few hundred examples don't teach well. **More LinguaSafe data (the full original dataset, mapped with the paper's rules) is the most promising next lever.**

### Extra source data: LinguaSafe (Dec 21)

`EXTRA_LINGUASAFE = True` in Cell 1 adds the Bangla prompts of **LinguaSafe** (Ning et al., 2025; Hugging Face `zhiyuan-ning/linguasafe`, CC BY-NC-SA 4.0), one of BanglaShield's six sources and our weakest one (57% accuracy on dev). Labels come from LinguaSafe's own harm level and subtype, using the BanglaShield paper's rules: level 0/1/2/3 → Safe/Offensive/Harmful/Severe, except that level-2 hate subtypes (Profanity, Age, Gender, Race, Sex Orientation, Religion, Other Hate Speech) and level-3 Profanity become Offensive.

- **The rules reproduce the official labels exactly:** 3,409 / 3,409 LinguaSafe prompts in the public BanglaShield data (100%). The notebook re-checks this on every run against the LinguaSafe prompts in train.csv and prints the agreement.
- Prompts already in train.csv or dev.csv are dropped (dev stays a fair check), and so are any already added by `EXTRA_TRAIN`.
- Bangla script only: LinguaSafe has no romanized or code-mixed versions.
- **Needs `pyarrow` and access to huggingface.co** (Colab has both; locally `pip install pyarrow`). The file is about 7 MB and is cached as `linguasafe.parquet` (git-ignored).
- As with `EXTRA_TRAIN`, some of these prompts may also be in the blind sets. That's allowed (public data with its own labels), but **treat leaderboard scores of such runs with caution.**

### Key finding (Dec 21): large models break the 0.73 ceiling

XLM-R large (EXP-008) scores **0.758** on dev, +0.027 over every base model, with the best romanized F1 (0.732) and USR 1.4%. It also lifts the ensemble to **0.779** (ENS-2). Next: MuRIL large, then large models with the extra data.

### New options (Dec 23): consistency loss, saved weights, predict-only

- **`CONSISTENCY = 1.0`**: cross-form consistency regularization, after xTune (Zheng et al., ACL 2021, "Consistency Regularization for Cross-Lingual Fine-Tuning"). Batches hold whole prompts (all their forms), and each row's prediction is pulled towards the mean prediction of its prompt's forms with a KL term. **The pairing is used only during training; prediction still labels every row from its own text**, as the test rules require. Use `BATCH = 9` (3 prompts × 3 forms).
- **`SAVE_MODEL = True`**: saves the best epoch's weights to `runs/<RUN_ID>/model` (~2 GB for a large model; git-ignored).
- **`LOAD_FROM = 'runs/<RUN_ID>/model'`**: skips training and predicts with saved weights. **On Jan 8 this predicts `test.csv` in minutes, with no retraining** (new `RUN_ID`, `PHASE = 'test'`). Tested: a load-only run reproduces the original predictions exactly.

**Ensemble policy from here:** keep the final ensemble small (2–3 strong models with saved weights), because every member must predict `test.csv` in the test phase.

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
| ✅ | EXP-006 | paper recipe: MuRIL base, `LR=3e-5`, `EPOCHS=10`: 0.728, no gain | Offensive class is small; the metric punishes unsafe→Safe | Dec 28 |
| ✅ | EXP-007 | MuRIL base + `EXTRA_TRAIN = True`: 0.728, no gain on dev | | Dec 21 |
| ✅ | EXP-008 | XLM-R large (`LR=1e-5`, `BATCH=8`, `GRAD_ACC=4`, `GRAD_CKPT=True`), no extra data: **0.758, best single** | | Dec 21 |
| ⏭ | EXP-009 | EXP-007 + `EXTRA_LINGUASAFE = True` (Colab) | | Dec 21 |
| ✅ | EXP-010 | MuRIL large (`google/muril-large-cased`), same settings as EXP-008: **0.768, best single; romanized 0.761** | | Dec 23 |
| ⏭ | EXP-011 | XLM-R large + `EXTRA_TRAIN` + `EXTRA_LINGUASAFE` (Colab) | | Dec 23 |
| ✅ | EXP-012 | **MuRIL large + `CONSISTENCY = 1.0`, `BATCH = 9`, `SAVE_MODEL = True`** (PC) | **0.7754** (new best single; romanized 0.782, forms agree 84%) | Dec 24 |
| ✅ | ENS-4 | EXP-008 + 010 + 012 (large models only), t=0.68 | 0.7925 dev | Dec 24 |
| | EXP-011 | best large model + extra data (`xlm-roberta-large`, `LR=1e-5`, `BATCH=8`, `GRAD_ACC=4`, `GRAD_CKPT=True` if needed), run overnight | bigger models usually add a few points | Dec 29–30 |
| | EXP-009/010 | best config with `SEED=7`, `SEED=123` | variance estimate + ensemble members | Dec 31–Jan 2 |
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
