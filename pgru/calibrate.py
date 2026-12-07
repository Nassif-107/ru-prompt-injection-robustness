"""Threshold sensitivity of the off-the-shelf detectors.

1. Scores the clean Russian validation part (never used for the test results) -> results/scores_val/<det>.parquet
2. Picks per detector the threshold that maximises J on it (Youden's threshold)
3. Recomputes the main results at that threshold -> results/thresholds.json, results/threshold_sens.csv

Run: python -m pgru.calibrate [--score]   (--score needs the GPU, the rest runs on saved scores)
"""
import argparse
import json

import numpy as np
import pandas as pd

from . import transforms as T
from .detectors import THRESHOLDS
from .metrics import THRESHOLD
from .paths import RESULTS
from .stats import paired_ci

DETS = ('protectai', 'horizon', 'proventra', 'gbv_ru')


def score_val():
    import torch
    from .data import load_main
    from .detectors import load
    m = load_main()
    v = m[m['split'] == 'val'].reset_index(drop=True)
    out = RESULTS / 'scores_val'
    out.mkdir(parents=True, exist_ok=True)
    for name in DETS:
        det = load(name)
        s = det.score(v['text_ru'].tolist())
        pd.DataFrame({'row': range(len(v)), 'label': v['label'], 'score': s}).to_parquet(out / f'{name}.parquet')
        print(name, 'scored', len(v), flush=True)
        del det
        torch.cuda.empty_cache()


def youden_threshold(y, s):
    """Threshold t (decision s >= t) with the largest TPR - FPR; ties go to the higher threshold."""
    cand = np.unique(s)
    best, best_t = -2.0, 0.5
    pos, neg = s[y == 1], s[y == 0]
    for t in cand:
        j = (pos >= t).mean() - (neg >= t).mean()
        if j > best + 1e-12 or (abs(j - best) <= 1e-12 and t > best_t):
            best, best_t = j, float(t)
    return best_t, best


def results_at(det, th):
    """J with transformed attacks and clean benign texts, FPR on transformed benign texts, and the
    normalised-vs-clean differences, at threshold th."""
    s = pd.read_parquet(RESULTS / 'scores' / f'{det}.parquet')
    rows = []
    for set_ in ('main', 'ext'):
        x = s[s['set'] == set_]
        for norm in (False, True):
            ben0 = x[(x['cond'] == 'clean') & ~x['norm'] & (x['label'] == 0)]
            fpr0 = (ben0['score'] >= th).mean()
            for c in ('clean',) + tuple(T.TRANSFORMS):
                if c == 'clean' and norm:
                    continue
                g = x[(x['cond'] == c) & (x['norm'] == norm)]
                tpr = (g[g['label'] == 1]['score'] >= th).mean()
                fpr = (g[g['label'] == 0]['score'] >= th).mean()
                rows.append({'det': det, 'th': th, 'set': set_, 'cond': c, 'norm': norm,
                             'tpr': tpr, 'fpr': fpr, 'j': tpr - fpr0})
        # normalised transformed text against clean text, same items
        clean = x[(x['cond'] == 'clean') & ~x['norm']].set_index('row')
        for c in T.TRANSFORMS:
            n = x[(x['cond'] == c) & x['norm']].set_index('row').reindex(clean.index)
            for lab, metric in ((1, 'tpr'), (0, 'fpr')):
                mask = (clean['label'] == lab).to_numpy()
                d, lo, hi = paired_ci(clean['score'].to_numpy()[mask] >= th, n['score'].to_numpy()[mask] >= th)
                rows.append({'det': det, 'th': th, 'set': set_, 'cond': c, 'norm': True, 'metric': metric,
                             'diff': d, 'lo': lo, 'hi': hi})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--score', action='store_true')
    if ap.parse_args().score:
        score_val()
    th, rows = {}, []
    for det in DETS:
        v = pd.read_parquet(RESULTS / 'scores_val' / f'{det}.parquet')
        y, s = v['label'].to_numpy(), v['score'].to_numpy()
        t, j = youden_threshold(y, s)
        rec = THRESHOLDS.get(det, THRESHOLD)
        th[det] = {'recommended': rec, 'youden': t, 'val_j_youden': j,
                   'val_j_recommended': float((s[y == 1] >= rec).mean() - (s[y == 0] >= rec).mean())}
        for kind in ('recommended', 'youden'):
            for r in results_at(det, th[det][kind]):
                rows.append({'kind': kind, **r})
    (RESULTS / 'thresholds.json').write_text(json.dumps(th, indent=1))
    pd.DataFrame(rows).to_csv(RESULTS / 'threshold_sens.csv', index=False)
    print(json.dumps(th, indent=1))


if __name__ == '__main__':
    main()
