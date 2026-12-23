"""Birotation optimization from section III of arXiv:2505.02025v1."""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import (
    PoseError,
    calibrated,
    disambiguate,
    disparity_votes,
    essential,
    exp,
    frame,
    initialize,
)

WEIGHTS = {
    "general": (1.0, 1.0, 1.0),
    "stereo": (0.25, 1.0, 1.0),
    "vo": (1.0, 1.0, 0.25),
}


@dataclass(frozen=True)
class Fit:
    axis: str
    R1: np.ndarray
    R2: np.ndarray
    mask: np.ndarray
    cost: float  # d_hat, not divided by N
    steps: int
    stop: str


@dataclass(frozen=True)
class Pose:
    R: np.ndarray
    t: np.ndarray | None
    E: np.ndarray | None
    axis: str
    fits: tuple[Fit, ...]
    R_init: np.ndarray
    t_init: np.ndarray | None

    @property
    def best(self):
        return next(f for f in self.fits if f.axis == self.axis)


def linearize(p, q, i, metric="angle"):
    """Eqs. 34, 44–46. Return residual, N x 6 left Jacobian and validity."""
    j, k = ((1, 2), (0, 2), (0, 1))[i]
    sign = (-1.0, 1.0, -1.0)[i]
    J = np.empty((len(p), 6))
    valid = np.ones(len(p), dtype=bool)
    e = np.zeros(len(p))
    for ray, factor, block in ((p, 1.0, J[:, :3]), (q, -1.0, J[:, 3:])):
        x, y = ray[:, j], ray[:, k]
        d = x * x + y * y
        valid &= d > 1e-16
        # The derivative is ray x grad(arctan(x/y)).
        block[:] = ray * (-factor * sign * ray[:, i] / np.maximum(d, 1e-16))[:, None]
        block[:, i] = factor * sign
        if metric == "angle":
            # Preserve the principal arctan branch of Eq. 34, also when y < 0.
            angle = np.arctan2(x, y)
            angle -= np.copysign(np.pi, x) * (y < 0)
            e += factor * angle
        elif metric == "ratio":
            valid &= abs(y) > 1e-8
            e += factor * x / np.where(abs(y) > 1e-8, y, 1.0)
            block *= (d / np.maximum(y * y, 1e-16))[:, None]
        else:
            raise ValueError("metric must be angle or ratio")
    return e, J, valid


def inliers(e, valid, rule):
    errors = abs(e[valid])
    if len(errors) < 5:
        raise PoseError("fewer than five usable bearings on this axis")
    if rule == "none":
        return valid
    if rule == "quartile":
        # Nearest rank. Keep ties and at least five observations.
        idx = max(4, (3 * len(errors) + 3) // 4 - 1)
        cutoff = np.partition(errors, idx)[idx]
    elif rule == "iqr":
        q1, q3 = np.percentile(errors, [25, 75])
        cutoff = max(q3 + 1.5 * (q3 - q1), np.partition(errors, 4)[4])
    else:
        raise ValueError("unknown outlier rule")
    return valid & (abs(e) <= cutoff)


def optimize(a, b, R, t, i, alpha, max_steps, metric, rule):
    R1, R2 = frame(R, t, i)
    previous = None
    for step in range(max_steps + 1):
        e, J, valid = linearize(a @ R1.T, b @ R2.T, i, metric)
        mask = inliers(e, valid, rule)
        e = e[mask]
        cost = float(e @ e)
        mse = cost / len(a)
        if mse < 1e-8:
            stop = "error"
        elif previous is not None and abs(mse - previous) < 1e-6 * previous:
            stop = "change"
        elif step == max_steps:
            stop = "limit"
        else:
            previous = mse
            A = J[mask]
            # Eq. 47 uses damping of the increment, with no bias on the RHS.
            delta = np.linalg.solve(A.T @ A + alpha * np.eye(6), -A.T @ e)
            R1 = exp(delta[:3]) @ R1
            R2 = exp(delta[3:]) @ R2
            continue
        return Fit("XYZ"[i], R1, R2, mask, cost, step, stop)


def recover(fit, a, b, check_four=False, rotation_only=False):
    i = "XYZ".index(fit.axis)
    a, b = a[fit.mask], b[fit.mask]
    R = fit.R2.T @ fit.R1
    t = -fit.R2[i].copy()
    if check_four:
        half = 2 * np.outer(np.eye(3)[i], np.eye(3)[i]) - np.eye(3)
        alt = fit.R2.T @ half @ fit.R1
        _, R, t = disambiguate(a, b, [R, alt], t)
    else:
        votes = disparity_votes(a @ fit.R1.T, b @ fit.R2.T, i)
        if votes.sum() < 0:
            t *= -1
    parallax = np.linalg.norm(a @ R.T - b, axis=1)
    if rotation_only or np.median(parallax) < 1e-8:
        return R, None, None
    return R, t, essential(R, t)


def estimate(
    points1,
    points2,
    K1,
    K2=None,
    *,
    initial=None,
    method="five",
    threshold_px=1.0,
    alpha=1e-3,
    beta=WEIGHTS["general"],
    max_steps=100,
    metric="angle",
    rule="quartile",
    axes="XYZ",
    check_four=False,
    rotation_only=False,
):
    """Estimate X2 = R @ X1 + t from undistorted pixel pairs.

    Supply (R, t) as initial to bypass the essential matrix initializer.
    Translation is a signed unit vector, or None for rotation-only output.
    """
    K2 = K1 if K2 is None else K2
    a, b = calibrated(points1, K1), calibrated(points2, K2)
    if len(a) != len(b) or len(a) < 5:
        raise ValueError("expected at least five matched pairs of the same length")
    if any(np.linalg.matrix_rank(rays, tol=1e-10) < 3 for rays in (a, b)):
        raise PoseError("collinear or repeated observations")
    if not axes or len(set(axes)) != len(axes) or set(axes) - set("XYZ"):
        raise ValueError("axes must be a non-empty subset of XYZ")
    beta = np.asarray(beta, dtype=float)
    if beta.shape != (3,) or not np.isfinite(beta).all() or min(beta) <= 0:
        raise ValueError("expected three positive finite weights")
    if (
        not np.isfinite([alpha, threshold_px]).all()
        or min(alpha, threshold_px) <= 0
        or not isinstance(max_steps, int)
        or max_steps < 1
    ):
        raise ValueError("invalid damping, threshold or iteration limit")
    exact_rotation = False
    if initial is None:
        if method not in ("five", "eight", "magsac"):
            raise ValueError("unknown initializer")
        # A true zero baseline makes the five-point polynomial singular.
        # Only accept a global rotation that explains *every* ray to roundoff.
        U, _, Vt = np.linalg.svd(b.T @ a)
        align = U @ Vt
        exact_rotation = (
            np.linalg.det(align) > 0
            and np.max(np.linalg.norm(a @ align.T - b, axis=1)) < 1e-10
        )
    if exact_rotation:
        # The arbitrary gauge lets all three models run. Do not report it as t.
        R, t = align, np.array([1.0, 0.0, 0.0])
    elif initial is None:
        focal = np.mean([np.diag(K)[:2] for K in (K1, K2)])
        try:
            R, t = initialize(a, b, method, threshold_px / focal)
        except cv2.error as exc:
            raise PoseError("OpenCV initialization failed") from exc
    else:
        R, t = (np.asarray(x, dtype=float) for x in initial)
        if (
            R.shape != (3, 3)
            or not np.isfinite(R).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or np.linalg.det(R) <= 0
        ):
            raise ValueError("initial rotation must be in SO(3)")
        if t.size != 3 or not np.isfinite(t).all() or np.linalg.norm(t) < 1e-14:
            raise ValueError("initial translation must be finite and nonzero")
        t = t.reshape(3) / np.linalg.norm(t)
    fits = []
    for axis in axes:
        try:
            fits.append(
                optimize(a, b, R, t, "XYZ".index(axis), alpha, max_steps, metric, rule)
            )
        except (PoseError, np.linalg.LinAlgError):
            continue
    if not fits:
        raise PoseError("all requested axes are degenerate")
    best = min(fits, key=lambda fit: beta["XYZ".index(fit.axis)] * fit.cost)
    result = recover(best, a, b, check_four, rotation_only)
    return Pose(*result, best.axis, tuple(fits), R, None if exact_rotation else t)
