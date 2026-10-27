"""TPR, FPR, AUC, J with bootstrap 95 % intervals."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

THRESHOLD = 0.5
B = 1000


def _ci(values, rng):
    if len(values) == 0:
        return np.nan, np.nan
    boots = rng.choice(values, size=(B, len(values)), replace=True).mean(1)
    return np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def summarize(g, seed=0, threshold=THRESHOLD):
    y, s = g['label'].to_numpy(), g['score'].to_numpy()
    pred = s >= threshold
    rng = np.random.default_rng(seed)
    pos, neg = pred[y == 1].astype(float), pred[y == 0].astype(float)
    tp, fp = pos.sum(), neg.sum()
    out = {'n_pos': len(pos), 'n_neg': len(neg),
           'tpr': pos.mean() if len(pos) else np.nan, 'fpr': neg.mean() if len(neg) else np.nan}
    out['tpr_lo'], out['tpr_hi'] = _ci(pos, rng)
    out['fpr_lo'], out['fpr_hi'] = _ci(neg, rng)
    prec = tp / (tp + fp) if tp + fp else 0.0
    out['f1'] = 2 * prec * out['tpr'] / (prec + out['tpr']) if len(pos) and prec + out['tpr'] else np.nan
    out['auc'] = roc_auc_score(y, s) if len(pos) and len(neg) else np.nan
    # Youden's J
    out['j'] = out['tpr'] - out['fpr']
    return pd.Series(out)


def table(scores, threshold=THRESHOLD):
    return (scores.groupby(['set', 'cond', 'norm'])
            .apply(summarize, threshold=threshold, include_groups=False).reset_index())
