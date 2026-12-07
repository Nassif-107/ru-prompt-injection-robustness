import numpy as np
from scipy.stats import norm

from pgru.stats import holm, mcnemar_p, paired_ci, prop_ci


def pairs(b10, b01, b11, b00):
    """x, y outcomes with the given counts of (1,0), (0,1), (1,1), (0,0) pairs."""
    x = np.r_[np.ones(b10), np.zeros(b01), np.ones(b11), np.zeros(b00)].astype(bool)
    y = np.r_[np.zeros(b10), np.ones(b01), np.ones(b11), np.zeros(b00)].astype(bool)
    return x, y


def test_no_discordant_pairs_closed_form():
    # with b = c = 0 Tango's limits are +-z^2 / (n + z^2)
    n, z = 559, norm.ppf(0.975)
    est, lo, hi = paired_ci(*pairs(0, 0, 300, 259))
    assert est == 0
    assert np.isclose(hi, z * z / (n + z * z), atol=1e-6) and np.isclose(lo, -hi, atol=1e-9)


def test_symmetry_and_containment():
    x, y = pairs(7, 2, 50, 241)
    est, lo, hi = paired_ci(x, y)
    est2, lo2, hi2 = paired_ci(y, x)
    assert np.isclose(est, -est2) and np.isclose(lo, -hi2) and np.isclose(hi, -lo2)
    assert lo < est < hi and est == (2 - 7) / 300


def test_extreme_difference():
    est, lo, hi = paired_ci(*pairs(0, 50, 0, 0))
    assert est == 1 and hi == 1 and 0.85 < lo < 1


def test_wider_at_higher_level():
    x, y = pairs(5, 1, 20, 1230)
    _, lo95, hi95 = paired_ci(x, y)
    _, lo99, hi99 = paired_ci(x, y, level=1 - 0.05 / 96)
    assert lo99 < lo95 and hi99 > hi95


def test_prop_ci_exact():
    lo, hi = prop_ci(0, 100)
    assert lo == 0 and np.isclose(hi, 1 - 0.025 ** (1 / 100))


def test_mcnemar_and_holm():
    x, y = pairs(10, 0, 5, 85)
    assert np.isclose(mcnemar_p(x, y), 2 * 0.5 ** 10)
    assert mcnemar_p(*pairs(0, 0, 3, 3)) == 1.0
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
