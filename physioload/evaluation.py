"""Leakage-safe calibration and A0-A4 selective evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import classification_auc, risk_coverage


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    coverage: float
    accepted_mae: float
    severe_error_rate: float
    objective: str


def temporal_median(values: np.ndarray, *, window: int = 5) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim < 1 or window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    result = np.empty_like(array)
    half = window // 2
    for index in range(len(array)):
        result[index] = np.nanmedian(array[max(0, index - half) : index + half + 1], axis=0)
    return result


def select_acceptance_threshold(
    errors_deg: np.ndarray,
    reliability: np.ndarray,
    severe_error: np.ndarray,
    *,
    minimum_coverage: float = 0.50,
) -> ThresholdSelection:
    """Select a reliability threshold using validation data only.

    The objective is minimum accepted MAE subject to a minimum coverage. Ties
    prefer greater coverage. The returned object records the selection rule.
    """

    errors = np.asarray(errors_deg, dtype=float).reshape(-1)
    scores = np.asarray(reliability, dtype=float).reshape(-1)
    severe = np.asarray(severe_error, dtype=int).reshape(-1)
    if not (len(errors) == len(scores) == len(severe)) or not len(errors):
        raise ValueError("validation arrays must be non-empty and aligned")
    candidates = np.unique(np.concatenate(([0.0], scores, [1.0])))
    feasible: list[ThresholdSelection] = []
    for threshold in candidates:
        accepted = scores >= threshold
        coverage = float(np.mean(accepted))
        if not np.any(accepted) or coverage < minimum_coverage:
            continue
        feasible.append(ThresholdSelection(
            threshold=float(threshold),
            coverage=coverage,
            accepted_mae=float(np.mean(errors[accepted])),
            severe_error_rate=float(np.mean(severe[accepted])),
            objective=f"minimum accepted MAE at coverage >= {minimum_coverage:.2f}",
        ))
    if not feasible:
        raise ValueError("no validation threshold satisfies minimum coverage")
    return min(feasible, key=lambda item: (item.accepted_mae, -item.coverage, item.threshold))


def selective_summary(errors_deg, reliability, statuses) -> dict:
    errors = np.asarray(errors_deg, dtype=float).reshape(-1)
    scores = np.asarray(reliability, dtype=float).reshape(-1)
    states = np.asarray(statuses, dtype=object).reshape(-1)
    if not (len(errors) == len(scores) == len(states)):
        raise ValueError("evaluation arrays must be aligned")
    accepted = states == "ACCEPTED"
    rejected = states == "REJECTED"
    not_computable = states == "NOT_COMPUTABLE"
    computable = ~not_computable
    curve = risk_coverage(errors[computable], scores[computable]) if np.any(computable) else {
        "aurc": 0.0, "coverage": np.array([]), "risk": np.array([])
    }
    return {
        "count": int(len(errors)),
        "accepted_fraction": float(np.mean(accepted)) if len(errors) else 0.0,
        "accepted_mae_deg": float(np.mean(errors[accepted])) if np.any(accepted) else None,
        "accepted_rmse_deg": float(np.sqrt(np.mean(errors[accepted] ** 2))) if np.any(accepted) else None,
        "rejected_count": int(np.sum(rejected)),
        "not_computable_count": int(np.sum(not_computable)),
        "aurc": float(curve["aurc"]),
    }


def severe_error_metrics(severe_error, severe_probability) -> dict[str, float]:
    y = np.asarray(severe_error, dtype=int)
    if len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return classification_auc(y, severe_probability)


def make_ablation_statuses(
    *,
    geometry_penalty: np.ndarray,
    score_a3: np.ndarray,
    score_a4: np.ndarray,
    physically_computable: np.ndarray,
    geometry_threshold: float,
    threshold_a3: float,
    threshold_a4: float,
) -> dict[str, np.ndarray]:
    geometry = np.asarray(geometry_penalty, float)
    a3 = np.asarray(score_a3, float)
    a4 = np.asarray(score_a4, float)
    computable = np.asarray(physically_computable, bool)
    if len({len(geometry), len(a3), len(a4), len(computable)}) != 1:
        raise ValueError("ablation inputs must be aligned")
    always = np.full(len(a3), "ACCEPTED", dtype=object)
    a2 = np.where(geometry <= geometry_threshold, "ACCEPTED", "REJECTED").astype(object)
    a3_status = np.where(a3 >= threshold_a3, "ACCEPTED", "REJECTED").astype(object)
    a4_status = np.where(~computable, "NOT_COMPUTABLE", np.where(a4 >= threshold_a4, "ACCEPTED", "REJECTED")).astype(object)
    return {"A0": always.copy(), "A1": always.copy(), "A2": a2, "A3": a3_status, "A4": a4_status}
