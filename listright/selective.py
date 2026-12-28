"""The maths of "not sure": selective classification and conformal sets.

A selective classifier answers only when its confidence is above a threshold.
- coverage = share of items it answers; risk = share of those it gets wrong.
- Sorting by confidence and answering the top k items, for every k, gives the
  risk-coverage curve. Its area (AURC, lower is better) scores the confidence
  itself, independent of any one threshold (Geifman & El-Yaniv, 2017).
- A conformal set replaces "not sure" with a short list of values that holds
  the right one with probability >= 1 - alpha (split conformal, LAC score).

Pure NumPy, no model code: inputs are confidences, correctness flags, probabilities.
"""

import math

import numpy as np


def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(coverage, risk) after answering the k most confident items, k = 1..n."""
    order = np.argsort(-confidence, kind="stable")
    wrong = 1.0 - correct[order].astype(float)
    k = np.arange(1, len(order) + 1)
    return k / len(order), np.cumsum(wrong) / k


def aurc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (mean risk over all coverages)."""
    return float(risk_coverage(confidence, correct)[1].mean())


def coverage_at_risk(confidence: np.ndarray, correct: np.ndarray, max_risk: float) -> float:
    """Largest coverage whose risk is <= max_risk (0 if even the top item is wrong)."""
    cov, risk = risk_coverage(confidence, correct)
    ok = np.nonzero(risk <= max_risk)[0]
    return float(cov[ok[-1]]) if len(ok) else 0.0


def binomial_upper(wrong: int, n: int, delta: float) -> float:
    """Clopper-Pearson upper bound: the largest error rate p that could still
    produce <= `wrong` errors in n tries with probability >= delta."""
    def cdf(p):  # P(X <= wrong) for X ~ Binomial(n, p), summed in log space
        if p >= 1.0:
            return 0.0 if wrong < n else 1.0
        logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(wrong + 1)]
        top = max(logs)
        return math.exp(top) * sum(math.exp(v - top) for v in logs)
    lo, hi = wrong / n, 1.0
    for _ in range(50):  # cdf falls as p rises: bisect for cdf(p) = delta
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > delta else (lo, mid)
    return hi


def threshold_for_risk(confidence: np.ndarray, correct: np.ndarray, max_risk: float,
                       delta: float = 0.1) -> float:
    """Lowest confidence threshold whose risk stays <= max_risk with prob. >= 1 - delta.

    Chosen on a calibration set. A candidate passes only if the Clopper-Pearson
    upper bound on its error rate is <= max_risk, so a lucky small sample can't
    pass. Returns +inf (never answer) when no threshold qualifies.
    shortcut: one bound per candidate, no union over candidates (Geifman's SGR
    splits delta across a binary search); fine for a demo, tighten if published.
    """
    order = np.argsort(-confidence, kind="stable")
    conf = confidence[order]
    wrong = np.cumsum(1 - correct[order].astype(int))
    best = float("inf")
    for k in range(1, len(order) + 1):
        if wrong[k - 1] / k <= max_risk and binomial_upper(int(wrong[k - 1]), k, delta) <= max_risk:
            best = float(conf[k - 1])
    return best


def conformal_quantile(probs_true: np.ndarray, alpha: float) -> float:
    """Split-conformal cut-off q from calibration probabilities of the TRUE value.

    Score = 1 - p(true value). A value joins the set when 1 - p <= q, so the set
    contains the truth with probability >= 1 - alpha on new items from the same
    distribution.
    """
    n = len(probs_true)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(1.0 - probs_true, level, method="higher"))


def prediction_sets(probs: np.ndarray, q: float) -> list[np.ndarray]:
    """Per item, the value indices with 1 - p <= q, most likely first (never empty)."""
    sets = []
    for p in probs:
        idx = np.nonzero(1.0 - p <= q)[0]
        if not len(idx):
            idx = np.array([int(p.argmax())])
        sets.append(idx[np.argsort(-p[idx])])
    return sets


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits * temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                    grid: np.ndarray = np.geomspace(0.05, 300, 160)) -> float:
    """Temperature scaling: the multiplier with the lowest log-loss on calibration data."""
    def nll(t):
        p = softmax(logits, t)[np.arange(len(labels)), labels]
        return -np.log(np.clip(p, 1e-12, None)).mean()
    return float(min(grid, key=nll))
