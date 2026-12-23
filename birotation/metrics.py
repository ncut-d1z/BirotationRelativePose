"""Section IV-C, signed translation and SuperGlue-style integrated recall."""

import numpy as np


def errors(R, t, truth_R, truth_t):
    # atan2 remains accurate for rotations very close to identity.
    M = truth_R.T @ R
    s = np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    er = np.degrees(np.arctan2(s, np.trace(M) - 1))
    if truth_t is None or np.linalg.norm(truth_t) == 0:
        return float(er), None
    if t is None or np.linalg.norm(t) == 0:
        return float(er), np.inf
    et = np.degrees(np.arctan2(np.linalg.norm(np.cross(t, truth_t)), t @ truth_t))
    return float(er), float(et)


def auc(values, thresholds=(1, 3, 5, 10)):
    """Percent. Failures are +infinity, kept in the recall denominator."""
    e = np.sort(np.asarray(values, dtype=float))
    if e.ndim != 1 or len(e) == 0 or np.isnan(e).any() or np.any(e < 0):
        raise ValueError("expected nonnegative errors")
    result = {}
    for limit in thresholds:
        n = np.searchsorted(e, limit)
        x = np.r_[0, e[:n], limit]
        y = np.r_[np.arange(n + 1), n] / len(e)
        result[f"auc{limit}"] = float(50 * np.diff(x) @ (y[1:] + y[:-1]) / limit)
    return result
