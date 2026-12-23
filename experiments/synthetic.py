"""Section IV-B3 and Fig. 7. Run with python -m experiments.synthetic."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from birotation import PoseError, estimate
from birotation.geometry import exp
from birotation.metrics import auc, errors

K = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 480.0], [0.0, 0.0, 1.0]])
SUITES = {
    "noise": np.arange(101) / 50,
    "outliers": np.arange(31) / 100,
    "rotation": (5, 10, 15),
    "axis": ("X", "Y", "Z"),
}


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def project(x, K):
    p = x @ K.T
    return p[:, :2] / p[:, 2:]


def scene(rng, suite, level, n=200):
    pure = suite == "rotation"
    R = exp(unit(rng) * np.deg2rad(rng.uniform(0, level if pure else 10)))
    if pure:
        t = np.zeros(3)
    elif suite == "axis":
        t = -np.eye(3)["XYZ".index(level)] * 0.5
    else:
        t = unit(rng) * rng.uniform(0.3, 0.8)
    # Retain exactly n common visible points sampled uniformly from the cube.
    pairs = []
    while sum(map(len, pairs)) < n:
        x = rng.uniform(-2, 2, (2 * n, 3)) + [0, 0, 6]
        p, q = project(x, K), project(x @ R.T + t, K)
        uv = np.column_stack((p, q))
        pairs.append(uv[((uv >= 0) & (uv < [1280, 960] * 2)).all(axis=1)])
    uv = np.vstack(pairs)[:n]
    sigma = np.full((n, 1), level if suite == "noise" else 0.1, dtype=float)
    if suite == "outliers":
        sigma[rng.choice(n, round(n * level), replace=False)] = 10.0
    uv += rng.normal(size=uv.shape) * sigma
    return uv[:, :2], uv[:, 2:], R, t


def evaluate(job):
    suite, level, count, seed, index = job
    cv2.setNumThreads(1)
    rows = []
    for trial in range(count):
        rng = np.random.default_rng([seed, list(SUITES).index(suite), index, trial])
        p, q, R, t = scene(rng, suite, level)
        poses = {}
        selected, steps, stop = "", "", ""
        try:
            fit = estimate(p, q, K, rotation_only=suite == "rotation")
            selected, steps, stop = fit.axis, fit.best.steps, fit.best.stop
            poses["five"] = (fit.R_init, fit.t_init)
            poses["bi"] = (fit.R, fit.t)
            if suite == "axis":
                for axis in "XYZ":
                    single = estimate(p, q, K, initial=poses["five"], axes=axis)
                    poses[axis] = (single.R, single.t)
                raw = estimate(p, q, K, initial=poses["five"], metric="ratio")
                poses["ratio"] = (raw.R, raw.t)
        except PoseError:
            pass
        for method in (
            ["five", "bi", "X", "Y", "Z", "ratio"]
            if suite == "axis"
            else ["five", "bi"]
        ):
            er, et = (
                errors(*poses[method], R, t)
                if method in poses
                else (np.inf, None if suite == "rotation" else np.inf)
            )
            rows.append(
                {
                    "suite": suite,
                    "level": level,
                    "trial": trial,
                    "method": method,
                    "rotation_deg": er,
                    "translation_deg": et,
                    "selected": selected if method == "bi" else "",
                    "steps": steps if method == "bi" else "",
                    "stop": stop if method == "bi" else "",
                }
            )
    return rows


def summary(rows):
    for method in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == method]
        er = np.array([r["rotation_deg"] for r in group])
        et = np.array([r["translation_deg"] for r in group])
        pure = group[0]["suite"] == "rotation"
        error = er if pure else np.maximum(er, et)
        ok = np.isfinite(error)
        yield dict(
            suite=group[0]["suite"],
            level=group[0]["level"],
            method=method,
            count=len(group),
            failed=int(sum(~ok)),
            limits=sum(r["stop"] == "limit" for r in group),
            rotation_deg=er[ok].mean() if ok.any() else "",
            translation_deg=et[ok].mean() if not pure and ok.any() else "",
            **auc(error),
        )


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/synthetic"))
    parser.add_argument("--seed", type=int, default=250502025)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for suite, levels in SUITES.items():
        n = {"rotation": 500, "axis": 300}.get(suite, 100)
        for i, level in enumerate(levels):
            if args.quick and i not in (0, len(levels) // 2, len(levels) - 1):
                continue
            jobs.append((suite, level, 3 if args.quick else n, args.seed, i))
    totals, raw = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, rows in enumerate(pool.map(evaluate, jobs)):
            totals.extend(summary(rows))
            raw.extend(rows)
            if i % 10 == 0:
                print(i + 1, len(jobs), rows[0]["suite"], rows[0]["level"], flush=True)
    write_csv(args.out / "summary.csv", totals)
    write_csv(args.out / "pairs.csv", raw)


if __name__ == "__main__":
    main()
