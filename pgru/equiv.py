"""Paired bootstrap CI of the TPR/FPR difference between normalised and clean text."""
import numpy as np
import pandas as pd

from . import transforms as T
from .detectors import THRESHOLDS
from .metrics import THRESHOLD
from .paths import RESULTS

B = 2000


def paired_ci(a, b, rng):
    """a, b: 0/1 decisions on the same items; CI of mean(b) - mean(a)."""
    n = len(a)
    idx = rng.integers(0, n, size=(B, n))
    d = b[idx].mean(1) - a[idx].mean(1)
    return float(b.mean() - a.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    rng = np.random.default_rng(0)
    rows = []
    for det in ('protectai', 'horizon', 'proventra', 'gbv_ru'):
        s = pd.read_parquet(RESULTS / 'scores' / f'{det}.parquet')
        th = THRESHOLDS.get(det, THRESHOLD)
        for set_ in ('main', 'ext'):
            x = s[s['set'] == set_]
            clean = x[(x['cond'] == 'clean') & ~x['norm']].set_index('row')
            for c in T.TRANSFORMS:
                n = x[(x['cond'] == c) & x['norm']].set_index('row').reindex(clean.index)
                for lab, metric in ((1, 'tpr'), (0, 'fpr')):
                    mask = (clean['label'] == lab).to_numpy()
                    a = (clean['score'].to_numpy()[mask] >= th).astype(float)
                    b = (n['score'].to_numpy()[mask] >= th).astype(float)
                    d, lo, hi = paired_ci(a, b, rng)
                    rows.append({'det': det, 'set': set_, 'cond': c, 'metric': metric, 'diff': d, 'lo': lo, 'hi': hi})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / 'equiv.csv', index=False)
    df['bound'] = df[['lo', 'hi']].abs().max(1)
    print(df.sort_values('bound', ascending=False).head(8).round(4).to_string(index=False))
    print('max |CI bound|:', round(df['bound'].max(), 4), '| share within 2 pp:', round((df['bound'] <= 0.02).mean(), 3))


if __name__ == '__main__':
    main()
