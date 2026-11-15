import numpy as np

from digital_twin import bootstrap as bs
from digital_twin.rq1_classification import confusion_columns, delta_f1_stat, macro_f1_from_counts
from sklearn.metrics import f1_score


def test_block_sums_match_brute_force():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(53, 2))
    L = 7
    sums = bs.moving_block_sums(x, L, 50, np.random.default_rng(1))
    # Replay the same RNG draws by hand.
    r = np.random.default_rng(1)
    n_full, rem = divmod(53, L)
    starts = r.integers(0, 53 - L + 1, size=(50, n_full))
    part = r.integers(0, 53 - rem + 1, size=50)
    for b in range(50):
        idx = np.concatenate([np.arange(s, s + L) for s in starts[b]] + [np.arange(part[b], part[b] + rem)])
        assert len(idx) == 53
        assert np.allclose(sums[b], x[idx].sum(axis=0))


def test_macro_f1_from_counts_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.where(rng.random(300) < 0.8, y, 1 - y)
    c = confusion_columns(y, p).sum(axis=0, keepdims=True)
    assert np.isclose(macro_f1_from_counts(c)[0], f1_score(y, p, average="macro"))
    allcn = np.zeros_like(y)
    c0 = confusion_columns(y, allcn).sum(axis=0, keepdims=True)
    assert np.isclose(macro_f1_from_counts(c0)[0], f1_score(y, allcn, average="macro", zero_division=0))


def test_delta_f1_ci_excludes_zero_for_strong_classifier():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.3).astype(int)
    pred = np.where(rng.random(1000) < 0.95, y, 1 - y)
    cols = np.hstack([confusion_columns(y, pred), confusion_columns(y, np.zeros_like(y))])
    res = bs.bootstrap_ci(cols, delta_f1_stat, 13, n_boot=500)
    d = bs.ci_decision(res["ci_low"], res["ci_high"])
    assert d["h0_rejected"] and d["supported"]


def test_ci_decision_contradicting_direction():
    d = bs.ci_decision(-0.3, -0.1)
    assert d["h0_rejected"] and not d["supported"] and d["direction"] == "contradicts"
    assert bs.ci_decision(-0.1, 0.2)["h0_rejected"] is False


def test_block_length_rule_bounds():
    rng = np.random.default_rng(0)
    assert bs.block_length_rule([rng.normal(size=2000)])["block_length"] == 13     # white noise -> floor
    ar = np.zeros(4000)
    for t in range(1, 4000):
        ar[t] = 0.97 * ar[t - 1] + rng.normal()
    assert bs.block_length_rule([ar])["block_length"] > 13
    assert bs.block_length_rule([ar])["block_length"] <= 104


def test_cluster_bootstrap_shape():
    x = np.ones((30, 2))
    sums = bs.cluster_sums(x, np.repeat(np.arange(6), 5), 20, np.random.default_rng(0))
    assert sums.shape == (20, 2) and np.allclose(sums, 30)
