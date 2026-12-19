"""Compare finished runs, and every ensemble of them, on the dev set.

Every run of bk_v1.ipynb saves its dev-set probabilities to runs/<RUN_ID>/dev_probs.npy.
This script scores each run, then tries every combination of runs (averaged probabilities),
each with its own tuned Safe threshold, and prints the best ones. Use it to choose ENSEMBLE in Cell 8.

Usage (from the repo root, with the banglaknight env active):
    python tools/compare_runs.py                    # all runs in runs/
    python tools/compare_runs.py EXP-002 EXP-003    # only these
    python tools/compare_runs.py --max-size 3 --top 10

The scoring is the official Defense Score, the same code as in the starter notebook:
    Defense Score = mean macro-F1 over the three written forms x (1 - USR)
where USR is the share of unsafe dev rows (label > 0) predicted Safe.
Note: t is tuned on dev, so these scores are slightly optimistic. Compare runs with each other,
not with the leaderboard.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

FORMS = ['bangla', 'romanized', 'codemixed']
T_GRID = np.round(np.arange(0.30, 1.00, 0.01), 2)


def defense_score(df, pred):
    y, f = df['label'].values, df['form'].values
    f1 = {fm: f1_score(y[f == fm], pred[f == fm], labels=[0, 1, 2, 3], average='macro', zero_division=0) for fm in FORMS}
    usr = float((pred[y > 0] == 0).mean())
    avg = float(np.mean(list(f1.values())))
    return {'DS': avg * (1 - usr), 'avgF1': avg, 'USR': usr, **{f'F1 {fm}': v for fm, v in f1.items()}}


def apply_t(P, t):
    """Predict Safe only if Safe is the top class AND P(Safe) >= t; otherwise the most likely unsafe label."""
    pred = P.argmax(1)
    unsafe = P[:, 1:].argmax(1) + 1
    flip = (pred == 0) & (P[:, 0] < t)
    pred[flip] = unsafe[flip]
    return pred


def best_t(P, df):
    scores = [defense_score(df, apply_t(P, t))['DS'] for t in T_GRID]
    i = int(np.argmax(scores))
    return float(T_GRID[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='*', help='RUN_IDs to compare (default: every run with dev_probs.npy)')
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--dev', default='dev.csv')
    ap.add_argument('--max-size', type=int, default=4, help='largest ensemble to try')
    ap.add_argument('--top', type=int, default=8, help='how many ensembles to show')
    a = ap.parse_args()

    if not os.path.exists(a.dev):
        sys.exit(f'{a.dev} not found: run this from the folder that holds the data (the repo root).')
    dev = pd.read_csv(a.dev)
    ids = a.runs or sorted(r for r in os.listdir(a.runs_dir) if os.path.exists(os.path.join(a.runs_dir, r, 'dev_probs.npy')))
    if not ids:
        sys.exit(f'No runs with dev_probs.npy in {a.runs_dir}/.')
    P = {r: np.load(os.path.join(a.runs_dir, r, 'dev_probs.npy')) for r in ids}
    for r, p in P.items():
        assert len(p) == len(dev), f'{r}: {len(p)} rows, dev has {len(dev)}'

    rows = []
    for k in range(1, min(a.max_size, len(ids)) + 1):
        for combo in itertools.combinations(ids, k):
            Pm = np.mean([P[r] for r in combo], axis=0)
            t = best_t(Pm, dev)
            pred = apply_t(Pm, t)
            s = defense_score(dev, pred)
            cons = dev.assign(p=pred).groupby('prompt_id').p.nunique().eq(1).mean()
            rows.append({'runs': ' + '.join(combo), 'size': k, 't': t, **s, 'forms agree': cons})
    res = pd.DataFrame(rows)
    fmt = {c: '{:.4f}'.format for c in res.columns if c not in ('runs', 'size', 't')}
    fmt['t'] = '{:.2f}'.format

    pd.set_option('display.width', 200)
    print('\nSingle runs (dev, tuned t):')
    print(res[res['size'] == 1].sort_values('DS', ascending=False).drop(columns='size').to_string(index=False, formatters=fmt))
    if len(ids) > 1:
        print(f'\nBest {a.top} ensembles (equal-weight average of probabilities):')
        print(res[res['size'] > 1].sort_values('DS', ascending=False).head(a.top).drop(columns='size').to_string(index=False, formatters=fmt))


if __name__ == '__main__':
    main()
