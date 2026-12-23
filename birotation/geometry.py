"""Geometry for X2 = R @ X1 + t. Each input bearing is stored as a row."""

import cv2
import numpy as np


class PoseError(RuntimeError):
    """No usable pose for the given observations."""


def calibrated(points, K):
    uv = np.asarray(points, dtype=float)
    K = np.asarray(K, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
        raise ValueError("expected finite (N, 2) image coordinates")
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], [0, 0, 1])
    ):
        raise ValueError(
            "expected a pinhole calibration matrix with positive focal lengths"
        )
    try:
        rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(K).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular calibration matrix") from exc
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def frame(R, t, i):
    """Eqs. 37–41, with normalized cross products and a parallel-axis guard."""
    r2 = np.empty((3, 3))
    r2[i] = -t / np.linalg.norm(t)
    ref = np.eye(3)[(i + 2) % 3]
    side = np.cross(ref, r2[i])
    if np.linalg.norm(side) < 1e-8:
        side = np.cross(np.eye(3)[np.argmin(np.abs(r2[i]))], r2[i])
    r2[(i + 1) % 3] = side / np.linalg.norm(side)
    r2[(i + 2) % 3] = np.cross(r2[i], r2[(i + 1) % 3])
    return r2 @ R, r2


def exp(w):
    return cv2.Rodrigues(np.asarray(w, dtype=float))[0]


def essential(R, t):
    x, y, z = t
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ R


def depth_votes(u, v, t):
    """Signs of the LS depths for d1*u - d2*v = -t, with unit u, v.

    Return +1 for two positive depths, -1 for two negative depths, else 0.
    The common denominator 1 - (u dot v)^2 is positive off parallel rays.
    """
    c = np.einsum("ni,ni->n", u, v)
    a, b = u @ t, v @ t
    d1, d2 = c * b - a, b - c * a
    return np.where((1 - c * c > 1e-14) & (d1 * d2 > 0), np.sign(d1), 0)


def disparity_votes(p, q, i):
    """Eq. 50 for positive transformed z. Use both original depths otherwise."""
    votes = depth_votes(p, q, -np.eye(3)[i])
    good = (p[:, 2] > 1e-10) & (q[:, 2] > 1e-10)
    j = i if i != 2 else 0
    x = p[good, j] / p[good, 2]
    y = q[good, j] / q[good, 2]
    diff = x - y if i != 2 else abs(y) - abs(x)
    votes[good] = np.where(abs(diff) > 1e-12, np.sign(diff), votes[good])
    return votes


def disambiguate(a, b, rotations, direction):
    """Select among two rotations and two signs, breaking ties by parallax."""
    best = None
    for R in rotations:
        u = a @ R.T
        votes = depth_votes(u, b, direction)
        positive = np.count_nonzero(votes > 0)
        negative = np.count_nonzero(votes < 0)
        score = (max(positive, negative), -np.median(np.linalg.norm(u - b, axis=1)))
        if best is None or score > best[0]:
            best = (score, R, direction if positive >= negative else -direction)
    return best


def initialize(a, b, method, threshold):
    """Calibrated 5-point RANSAC, 5-point MAGSAC or linear 8-point DLT."""
    x = a[:, :2] / a[:, 2:]
    y = b[:, :2] / b[:, 2:]
    if method == "eight":
        if len(x) < 8:
            raise ValueError("eight-point initialization requires at least 8 matches")
        E, mask = cv2.findFundamentalMat(x, y, cv2.FM_8POINT)
    elif method in ("five", "magsac"):
        flag = cv2.RANSAC if method == "five" else cv2.USAC_MAGSAC
        E, mask = cv2.findEssentialMat(
            x, y, np.eye(3), method=flag, prob=0.999, threshold=threshold, maxIters=1000
        )
    else:
        raise ValueError("unknown initializer")
    if E is None or mask is None or mask.sum() < 5:
        raise PoseError("initialization failed")
    keep = mask.ravel().astype(bool)
    # A minimal five-point sample can return several stacked essential matrices.
    candidates = []
    for model in E.reshape(-1, 3, 3):
        if not np.isfinite(model).all() or np.linalg.norm(model) < 1e-14:
            continue
        r, s, t = cv2.decomposeEssentialMat(model)
        candidates.append(disambiguate(a[keep], b[keep], [r, s], t.ravel()))
    if not candidates:
        raise PoseError("no finite essential matrix")
    return max(candidates, key=lambda x: x[0])[1:]
