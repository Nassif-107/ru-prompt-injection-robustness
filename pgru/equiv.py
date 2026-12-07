"""Effect of normalisation on the off-the-shelf detectors, 96 paired comparisons
(4 detectors x 6 transformations x 2 sets x TPR/FPR).

equiv.csv:    normalised transformed text vs clean text: difference of TPR or FPR with Tango's 95 % score
              interval and with the simultaneous interval of level 1 - 0.05/96 (Bonferroni)
mcnemar.csv:  transformed text without vs with normalisation: exact McNemar test, Holm and Bonferroni
              adjusted p-values over the same 96 comparisons
"""
import numpy as np
import pandas as pd

from . import transforms as T
from .detectors import THRESHOLDS
from .metrics import THRESHOLD
from .paths import RESULTS
from .stats import holm, mcnemar_p, paired_ci

DETS = ('protectai', 'horizon', 'proventra', 'gbv_ru')


def main():
    rows, tests = [], []
    m = len(DETS) * len(T.TRANSFORMS) * 2 * 2
    for det in DETS:
        s = pd.read_parquet(RESULTS / 'scores' / f'{det}.parquet')
        th = THRESHOLDS.get(det, THRESHOLD)
        for set_ in ('main', 'ext'):
            x = s[s['set'] == set_]
            clean = x[(x['cond'] == 'clean') & ~x['norm']].set_index('row')
            for c in T.TRANSFORMS:
                raw = x[(x['cond'] == c) & ~x['norm']].set_index('row').reindex(clean.index)
                nrm = x[(x['cond'] == c) & x['norm']].set_index('row').reindex(clean.index)
                for lab, metric in ((1, 'tpr'), (0, 'fpr')):
                    mask = (clean['label'] == lab).to_numpy()
                    a = clean['score'].to_numpy()[mask] >= th
                    r = raw['score'].to_numpy()[mask] >= th
                    b = nrm['score'].to_numpy()[mask] >= th
                    d, lo, hi = paired_ci(a, b)
                    _, slo, shi = paired_ci(a, b, level=1 - 0.05 / m)
                    rows.append({'det': det, 'set': set_, 'cond': c, 'metric': metric, 'n': int(mask.sum()),
                                 'diff': d, 'lo': lo, 'hi': hi, 'sim_lo': slo, 'sim_hi': shi})
                    tests.append({'det': det, 'set': set_, 'cond': c, 'metric': metric,
                                  'raw_minus_clean': r.mean() - a.mean(), 'change': b.mean() - r.mean(),
                                  'p': mcnemar_p(r, b)})
    e = pd.DataFrame(rows)
    e.to_csv(RESULTS / 'equiv.csv', index=False)
    t = pd.DataFrame(tests)
    t['p_holm'] = holm(t['p'])
    t['p_bonf'] = np.minimum(t['p'] * len(t), 1.0)
    t.to_csv(RESULTS / 'mcnemar.csv', index=False)
    e['bound'] = e[['lo', 'hi']].abs().max(axis=1)
    e['sim_bound'] = e[['sim_lo', 'sim_hi']].abs().max(axis=1)
    print('within 2 pp, 95 %:', int((e['bound'] <= 0.02).sum()), '/', len(e),
          '| simultaneous:', int((e['sim_bound'] <= 0.02).sum()), '| max bound', round(e['bound'].max(), 4))
    print('McNemar significant: raw', int((t['p'] < 0.05).sum()), 'Holm', int((t['p_holm'] < 0.05).sum()),
          'Bonferroni', int((t['p_bonf'] < 0.05).sum()), 'of', len(t))
    ns = t[t['p_holm'] >= 0.05]
    print('not significant after Holm, largest |raw - clean|:', round(ns['raw_minus_clean'].abs().max(), 4),
          '| largest |change|:', round(ns['change'].abs().max(), 4))


if __name__ == '__main__':
    main()
