"""Metrics and bootstrap intervals, all computed from confusion matrices."""

from collections.abc import Sequence

import numpy as np

METRICS = ("macro_f1", "accuracy")


def scores(y: np.ndarray, p: np.ndarray, n_classes: int) -> dict[str, float]:
    """y and p are integer class codes. A class absent from both y and p is ignored."""
    cm = np.bincount(y * n_classes + p, minlength=n_classes**2).reshape(n_classes, n_classes)
    support = cm.sum(0) + cm.sum(1)
    f1 = 2 * np.diag(cm)[support > 0] / support[support > 0]
    return {"macro_f1": float(f1.mean()), "accuracy": float(np.trace(cm) / cm.sum())}


def per_class_f1(y: np.ndarray, p: np.ndarray, labels: Sequence[str]) -> dict[str, float]:
    return {name: float(2 * ((y == i) & (p == i)).sum() / max(1, (y == i).sum() + (p == i).sum()))
            for i, name in enumerate(labels)}


def bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], n_classes: int, pairs: Sequence[tuple[str, str]] = (),
              reps: int = 1000, seed: int = 0) -> dict[str, dict]:
    """Percentile 95% intervals. All models share the same resamples, so differences are paired."""
    rng = np.random.default_rng(seed)
    draws: dict[str, dict[str, list[float]]] = {m: {k: [] for k in METRICS} for m in preds}
    for _ in range(reps):
        idx = rng.integers(0, len(y), len(y))
        for name, p in preds.items():
            for k, v in scores(y[idx], p[idx], n_classes).items():
                draws[name][k].append(v)

    def interval(values: np.ndarray) -> list[float]:
        return [float(v) for v in np.percentile(values, [2.5, 97.5])]

    point = {name: scores(y, p, n_classes) for name, p in preds.items()}
    out: dict[str, dict] = {"models": {}, "differences": {}}
    for name in preds:
        out["models"][name] = {k: {"value": point[name][k], "ci95": interval(np.array(draws[name][k]))}
                               for k in METRICS}
    for a, b in pairs:
        out["differences"][f"{a} - {b}"] = {
            k: {"value": point[a][k] - point[b][k],
                "ci95": interval(np.array(draws[a][k]) - np.array(draws[b][k]))} for k in METRICS}
    return out
