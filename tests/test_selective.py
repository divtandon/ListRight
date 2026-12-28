import numpy as np

from listright.selective import (aurc, conformal_quantile, coverage_at_risk, fit_temperature,
                                 prediction_sets, risk_coverage, softmax, threshold_for_risk)


def test_risk_coverage_answers_most_confident_first():
    conf = np.array([0.9, 0.1, 0.5])
    correct = np.array([1, 0, 1])
    cov, risk = risk_coverage(conf, correct)
    assert np.allclose(cov, [1 / 3, 2 / 3, 1])
    assert np.allclose(risk, [0, 0, 1 / 3])  # the wrong one is least confident, so it comes last


def test_aurc_rewards_confidence_that_ranks_errors_last():
    correct = np.array([1, 1, 1, 0])
    good = np.array([0.9, 0.8, 0.7, 0.1])  # wrong item has the lowest confidence
    bad = np.array([0.1, 0.8, 0.7, 0.9])   # wrong item has the highest
    assert aurc(good, correct) < aurc(bad, correct)
    assert coverage_at_risk(good, correct, 0.0) == 0.75


def test_threshold_for_risk_needs_enough_evidence():
    rng = np.random.default_rng(0)
    conf = rng.random(2000)
    correct = rng.random(2000) < conf  # higher confidence -> more often right
    t = threshold_for_risk(conf, correct, max_risk=0.1)
    answered = conf >= t
    assert 0 < answered.mean() < 1
    assert 1 - correct[answered].mean() <= 0.1
    # Three lucky right answers are not proof of <= 10% risk.
    assert threshold_for_risk(np.array([0.9, 0.8, 0.7]), np.array([1, 1, 1]), 0.1) == float("inf")


def test_conformal_sets_reach_target_coverage():
    rng = np.random.default_rng(1)
    n, k = 4000, 5
    logits = rng.normal(size=(n, k))
    labels = np.array([rng.choice(k, p=p) for p in softmax(logits)])  # truth drawn from the model
    probs = softmax(logits)
    q = conformal_quantile(probs[:2000, :][np.arange(2000), labels[:2000]], alpha=0.1)
    sets = prediction_sets(probs[2000:], q)
    hit = np.mean([labels[2000 + i] in s for i, s in enumerate(sets)])
    assert hit >= 0.88  # 0.9 target, small-sample slack
    assert all(len(s) >= 1 for s in sets)


def test_fit_temperature_sharpens_overly_flat_scores():
    labels = np.array([0, 1, 2] * 50)
    logits = np.eye(3)[labels] * 0.05  # right answer always on top, but tiny gaps
    assert fit_temperature(logits, labels) > 50


def test_binomial_upper_matches_known_values():
    from listright.selective import binomial_upper
    # 0 errors in 22 tries: (0.1)^(1/22) rule -> upper bound 1 - 0.1**(1/22) ~ 0.0994
    assert abs(binomial_upper(0, 22, 0.1) - (1 - 0.1 ** (1 / 22))) < 1e-6
    assert binomial_upper(5, 100, 0.1) > 0.05  # always above the measured rate
