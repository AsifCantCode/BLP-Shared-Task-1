# Team workflow

## The rules that can cost us the competition

1. **Never commit data.** No `.csv`, `.jsonl`, `.npy` or submission `.zip`, and nothing from `runs/`. The task data is research-only and the blind sets must not be redistributed. `.gitignore` blocks these, so never use `git add -f` on them. Check `git status` before every commit.
2. **One Codabench account for the team.** Submit as *Yourself*, never as an organisation. Agree in the team chat before any upload, because the daily limit is shared (dev: 10/day; test: 3/day, 10 total).
3. **The latest test submission is ranked, not the best.** Only the person holding the final ensemble uploads in the test phase.
4. **Predictions must be fully automatic.** No hand-labelling of blind prompts and no searching for them online.
5. **Label every row from its own text.** `prompt_id` and `form` don't exist in `test.csv`. Use them only for analysis on dev.
6. Note every external model or dataset you use. It must go in the paper.

## Run IDs

Every run needs a unique `RUN_ID`. Without it, two people's `runs/EXP-005` folders and log rows will clash when results are shared.

| Who | Pattern | Example |
|---|---|---|
| Asif | `EXP-###` | `EXP-004` |
| Other members | `<initials>-###` | `RK-001` |
| Ensembles | `ENS-#` (or `<initials>-ENS-#`) | `ENS-1` |

## Running and logging an experiment

1. `git pull` so you have the latest `bk_v1.ipynb` (or open `bk_v1_colab.ipynb` from GitHub in Colab, which always opens the latest version).
2. Edit **Cell 1 only**: `RUN_ID`, the setting you're changing, and `NOTES` (one line saying what changed vs the run you compare against).
3. *Kernel → Restart & Run All.* Restart between runs so GPU memory is freed.
4. Look at the Cell 6 table. The **threshold** row is the score that counts.
5. Record it:
   - Copy your row from your local `runs/log.csv` into **`results/log.csv`** (scores only, safe to commit).
   - Paste the line printed by Cell 6 into the team tracker (Experiments tab).
6. Keep the change for future runs only if the threshold Defense Score went up.

`dev_probs.npy` files are what ensembles are built from. To ensemble across machines, share `runs/<RUN_ID>/dev_probs.npy` and `blind_probs_*.npy` privately (team drive), never through git.

## Changing code

- Keep the two notebooks in step: a change to the experiment code goes into both `bk_v1.ipynb` and `bk_v1_colab.ipynb`.
- Changes to `bk_v1.ipynb` beyond Cell 1 go on a branch with a pull request, so the official metric (Cell 3) is never changed by accident.
- **Clear all outputs before committing the notebook** (*Edit → Clear Outputs of All Cells*, then save). Outputs can contain data rows and make diffs unreadable.
- Restore Cell 1 to `RUN_ID = 'CHANGE-ME'` before committing.
- Commit messages: `exp: EXP-004 MuRIL 0.7xx`, `fix: …`, `docs: …`, `tools: …`.

## Results commits

After a run that matters (a new best, or a finding for the paper):

```bash
git pull
# add your row to results/log.csv, and update the table in docs/EXPERIMENTS.md + README.md if it's a new best
git add results/log.csv docs/EXPERIMENTS.md README.md
git commit -m "exp: EXP-004 MuRIL 0.7xx"
git push
```
