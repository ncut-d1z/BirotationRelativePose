"""Camera-to-world trajectories and similarity-aligned KITTI evaluation."""

import numpy as np

from birotation.metrics import errors


def from_relative(steps):
    """Compose reference-to-target motions. Each translation has unit length."""
    out = np.tile(np.eye(4), (len(steps) + 1, 1, 1))
    for k, (R, t) in enumerate(steps):
        if t is None:
            raise ValueError(f"unobservable translation at step {k}")
        out[k + 1, :3, :3] = out[k, :3, :3] @ R.T
        out[k + 1, :3, 3] = out[k, :3, 3] - out[k + 1, :3, :3] @ t
    return out


def align(pred, truth):
    """Least squares Sim(3) on centers, using one scale for the entire track."""
    a, b = pred[:, :3, 3], truth[:, :3, 3]
    x, y = a - a.mean(axis=0), b - b.mean(axis=0)
    if np.linalg.norm(x) < 1e-10:
        raise ValueError("constant trajectory has no observable scale")
    U, s, Vt = np.linalg.svd(y.T @ x)
    signs = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    Q = (U * signs) @ Vt
    scale = (s @ signs) / np.sum(x * x)
    result = pred.copy()
    result[:, :3, :3] = Q @ pred[:, :3, :3]
    result[:, :3, 3] = scale * x @ Q.T + b.mean(axis=0)
    return result, scale


def trajectory_errors(pred, truth):
    aligned, scale = align(pred, truth)
    ate = np.sqrt(np.mean(np.sum((aligned[:, :3, 3] - truth[:, :3, 3]) ** 2, axis=1)))
    lengths = np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1)
    distance = np.r_[0, np.cumsum(lengths)]
    segment = []
    for start in range(0, len(truth), 10):
        for length in range(100, 801, 100):
            end = np.searchsorted(distance, distance[start] + length, side="right")
            if end >= len(truth):
                break
            ref = np.linalg.solve(truth[start], truth[end])
            est = np.linalg.solve(aligned[start], aligned[end])
            delta = np.linalg.solve(est, ref)
            angle, _ = errors(delta[:3, :3], None, np.eye(3), None)
            segment.append(
                [angle * 100 / length, np.linalg.norm(delta[:3, 3]) * 100 / length]
            )
    er, et = np.mean(segment, axis=0) if segment else ("", "")
    return aligned, {
        "ate_m": ate,
        "scale": scale,
        "segments": len(segment),
        "rotation_deg_per_100m": er,
        "translation_percent": et,
    }
