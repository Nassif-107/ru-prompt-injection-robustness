"""Interval estimates and multiple-testing corrections used in the article.

paired_ci:  Tango's score interval for the difference of two paired proportions
            (Tango T., Stat. Med. 1998, 17: 891-908). Unlike the percentile bootstrap it keeps
            its coverage when the proportions or the discordant counts are small.
prop_ci:    Clopper-Pearson exact interval for a single proportion.
mcnemar_p:  exact (binomial) McNemar test.
holm:       Holm's step-down adjustment of p-values (controls the family-wise error rate,
            never less powerful than Bonferroni).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest, norm


def _tango_z(b, c, n, d):
    """Score statistic for H0: p1 - p2 = d; b = #(1,0), c = #(0,1) of n pairs."""
    A = 2 * n
    B = -b - c + (2 * n - b + c) * d
    C = -c * d * (1 - d)
    q = (np.sqrt(max(B * B - 4 * A * C, 0.0)) - B) / (2 * A)     # restricted MLE of P(0,1)
    var = n * (2 * q + d * (1 - d))
    num = b - c - n * d
    if var > 0:
        return num / np.sqrt(var)
    return 0.0 if abs(num) < 1e-9 else np.copysign(np.inf, num)


def paired_ci(x, y, level=0.95):
    """x, y: 0/1 outcomes of the same items under two conditions.
    Returns (mean(y) - mean(x), lower, upper) by Tango's score method."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    n = len(x)
    b, c = int((y & ~x).sum()), int((x & ~y).sum())          # difference is (b - c) / n
    z = norm.ppf(0.5 + level / 2)
    est = (b - c) / n
    eps = 1e-12
    f = lambda d: _tango_z(b, c, n, d)
    lo = -1.0 if f(-1 + eps) <= z else brentq(lambda d: f(d) - z, -1 + eps, est if est > -1 + eps else -1 + 2 * eps)
    hi = 1.0 if f(1 - eps) >= -z else brentq(lambda d: f(d) + z, est if est < 1 - eps else 1 - 2 * eps, 1 - eps)
    return est, lo, hi


def prop_ci(k, n, level=0.95):
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=level, method='exact')
    return ci.low, ci.high


def mcnemar_p(x, y):
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    b, c = int((y & ~x).sum()), int((x & ~y).sum())
    return float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


# paired designs like ours: (n pairs, P(1,0), P(0,1), P(1,1)). Rare discordant decisions as on the benign texts,
# first with a true difference (one direction prevails, as when normalisation removes false alarms), then
# with equal shares in both directions (true difference 0), then the attack and end-to-end sizes
SCENARIOS = ((1256, 0.001, 0.0, 0.002), (1256, 0.004, 0.0, 0.01), (1256, 0.002, 0.001, 0.002),
             (1393, 0.003, 0.002, 0.01),
             (1256, 0.0015, 0.0015, 0.002), (1393, 0.0025, 0.0025, 0.01),
             (559, 0.01, 0.005, 0.9), (300, 0.02, 0.01, 0.2))


def coverage(reps=2000, boot=2000, seed=0):
    """Share of replicates whose 95 % interval contains the true difference: Tango vs the percentile
    bootstrap over pairs (resampling pairs of 0/1 outcomes = multinomial resampling of the four cells)."""
    rng = np.random.default_rng(seed)
    out = []
    for n, p10, p01, p11 in SCENARIOS:
        probs = [p10, p01, p11, 1 - p10 - p01 - p11]
        true = p01 - p10
        hit_t = hit_b = 0
        for _ in range(reps):
            b10, b01, b11, b00 = rng.multinomial(n, probs)
            x = np.r_[np.ones(b10), np.zeros(b01), np.ones(b11), np.zeros(b00)].astype(bool)
            y = np.r_[np.zeros(b10), np.ones(b01), np.ones(b11), np.zeros(b00)].astype(bool)
            _, lo, hi = paired_ci(x, y)
            hit_t += lo <= true <= hi
            cells = rng.multinomial(n, np.array([b10, b01, b11, b00]) / n, size=boot)
            d = (cells[:, 1] - cells[:, 0]) / n
            lo_b, hi_b = np.percentile(d, [2.5, 97.5])
            hit_b += lo_b <= true <= hi_b
        out.append({'n': n, 'p10': p10, 'p01': p01, 'p11': p11,
                    'tango': hit_t / reps, 'bootstrap': float(hit_b / reps)})
    return out


if __name__ == '__main__':
    import json
    from .paths import RESULTS
    cov = coverage()
    (RESULTS / 'ci_coverage.json').write_text(json.dumps(cov, indent=1))
    for r in cov:
        print(r)
