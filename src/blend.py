"""Blend per-model predictions: weighted probability, logit, or rank average.

Rank blending needs a reference distribution so that one API record can be
ranked. Each model's OOF predictions are summarized as a quantile grid, and a
prediction p becomes its empirical CDF value F(p). The weighted rank score is
then mapped back to a probability by quantile-matching it onto the OOF
probability blend. This map is monotone, so it keeps the rank blend's ordering
(and its AUC) while returning probability-scale values for the risk labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

METHODS = ("prob", "logit", "rank")
_GRID = np.linspace(0.0, 1.0, 2001)
_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _quantiles(x: np.ndarray) -> np.ndarray:
    return np.quantile(x, _GRID)


def _cdf(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.interp(x, ref, _GRID)


@dataclass
class Blender:
    method: str
    weights: dict[str, float]
    # Rank method only: per-model OOF quantiles, rank-score quantiles, prob-blend quantiles.
    ref: dict[str, np.ndarray] = field(default_factory=dict)
    score_ref: np.ndarray | None = None
    prob_ref: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"Unknown blend method '{self.method}'")
        total = sum(self.weights.values())
        if total <= 0:
            raise ValueError("Blend weights must sum to a positive number")
        self.weights = {k: float(v) / total for k, v in self.weights.items()}

    def _score(self, preds: dict[str, np.ndarray]) -> np.ndarray:
        if self.method == "prob":
            return sum(w * preds[k] for k, w in self.weights.items())
        if self.method == "logit":
            z = sum(w * _logit(preds[k]) for k, w in self.weights.items())
            return 1 / (1 + np.exp(-z))
        return sum(w * _cdf(preds[k], self.ref[k]) for k, w in self.weights.items())

    def blend(self, preds: dict[str, np.ndarray]) -> np.ndarray:
        score = self._score(preds)
        if self.method == "rank":
            score = np.interp(_cdf(score, self.score_ref), _GRID, self.prob_ref)
        return np.clip(score, 0.0, 1.0)

    @classmethod
    def fit_rank(cls, weights: dict[str, float], oof: dict[str, np.ndarray]) -> Blender:
        b = cls("rank", weights, ref={k: _quantiles(oof[k]) for k in weights})
        b.score_ref = _quantiles(b._score(oof))
        b.prob_ref = _quantiles(Blender("prob", weights)._score(oof))
        return b


def optimize_weights(
    y: np.ndarray, scores: dict[str, np.ndarray], combine
) -> tuple[dict[str, float], float]:
    """Non-negative weights maximizing OOF ROC AUC (Nelder-Mead, several starts)."""
    names = list(scores)
    if len(names) == 1:
        return {names[0]: 1.0}, float(roc_auc_score(y, scores[names[0]]))
    mat = np.column_stack([scores[n] for n in names])

    def auc(w: np.ndarray) -> float:
        w = np.abs(w)
        return float(roc_auc_score(y, combine(mat, w / w.sum()))) if w.sum() > 0 else 0.5

    singles = [auc(np.eye(len(names))[i]) for i in range(len(names))]
    starts = [np.ones(len(names)), np.eye(len(names))[int(np.argmax(singles))] + 0.1]
    best_w, best = starts[0], auc(starts[0])
    for x0 in starts:
        res = minimize(lambda w: -auc(w), x0, method="Nelder-Mead",
                       options={"maxiter": 60 * len(names), "xatol": 1e-3, "fatol": 1e-7})
        if -res.fun > best:
            best_w, best = res.x, -res.fun
    w = np.abs(best_w)
    w = w / w.sum()
    return {n: round(float(v), 6) for n, v in zip(names, w)}, best


def _lin(mat: np.ndarray, w: np.ndarray) -> np.ndarray:
    return mat @ w


def compare_blends(y: np.ndarray, oof: dict[str, np.ndarray]) -> tuple[Blender, list[dict]]:
    """Score equal and optimized weights for each method; return the best blender and a table."""
    logits = {k: _logit(v) for k, v in oof.items()}
    ranks = {k: _cdf(v, _quantiles(v)) for k, v in oof.items()}
    spaces = {"prob": oof, "logit": logits, "rank": ranks}
    equal = {k: 1.0 for k in oof}

    rows, candidates = [], []
    for method, space in spaces.items():
        for kind in ("equal", "optimized"):
            if kind == "equal":
                w = dict(equal)
                score = float(roc_auc_score(y, _lin(np.column_stack(list(space.values())), np.ones(len(space)) / len(space))))
            else:
                w, score = optimize_weights(y, space, _lin)
            rows.append({"method": method, "weights": kind, "oof_roc_auc": round(score, 6),
                         "weight_values": {k: round(v / sum(w.values()), 6) for k, v in w.items()}})
            candidates.append((score, method, w))

    # Ties go to the simpler method (prob, then logit, then rank) via stable sort order.
    order = {m: i for i, m in enumerate(METHODS)}
    score, method, w = max(candidates, key=lambda c: (round(c[0], 7), -order[c[1]]))
    w = {k: v for k, v in w.items() if v / sum(w.values()) > 1e-4}  # drop unused members
    blender = Blender.fit_rank(w, oof) if method == "rank" else Blender(method, w)
    return blender, rows
