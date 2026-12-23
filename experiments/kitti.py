"""Evaluate calibrated KITTI grayscale stereo or consecutive monocular pairs."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from birotation import WEIGHTS, PoseError, estimate
from birotation.metrics import auc, errors
from experiments.synthetic import write_csv
from experiments.trajectory import from_relative, trajectory_errors


def read_poses(path):
    data = np.loadtxt(path, ndmin=2)
    truth = np.tile(np.eye(4), (len(data), 1, 1))
    truth[:, :3, :] = data.reshape(-1, 3, 4)
    return truth


def calibration(path):
    params = {}
    for line in path.read_text().splitlines():
        if line.startswith(("P0:", "P1:")):
            key, values = line.split(":")
            params[key] = np.fromstring(values, sep=" ").reshape(3, 4)
    p, q = params["P0"], params["P1"]
    K1, K2 = p[:, :3], q[:, :3]
    return K1, K2, np.linalg.solve(K2, q[:, 3]) - np.linalg.solve(K1, p[:, 3])


def solve(xy, K1, K2, task):
    if len(xy) < 5:
        return None
    try:
        return estimate(xy[:, :2], xy[:, 2:], K1, K2, beta=WEIGHTS[task])
    except PoseError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", type=Path)
    parser.add_argument("calib", type=Path)
    parser.add_argument(
        "--poses", type=Path, help="KITTI 3x4 ground truth. Omit for stereo."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    K1, K2, baseline = calibration(args.calib)
    task = "vo" if args.poses else "stereo"
    paths = sorted(args.matches.glob("[0-9]" * 6 + ".npy"))
    if not paths or any(int(p.stem) != i for i, p in enumerate(paths)):
        parser.error("expected consecutive match files from zero")
    if task == "vo":
        K2 = K1
        truth = read_poses(args.poses)
        if len(truth) != len(paths) + 1:
            parser.error("one consecutive match file required per ground-truth step")
    records, totals = [], []
    tracks = {"five": [], "bi": []}
    for i, path in enumerate(paths):
        xy = np.load(path, allow_pickle=False)
        fit = solve(xy, K1, K2, task)
        if task == "vo":
            T = np.linalg.solve(truth[i + 1], truth[i])
            r0, t0 = T[:3, :3], T[:3, 3]
        else:
            r0, t0 = np.eye(3), baseline
        for method, steps in tracks.items():
            R, t = (
                (None, None)
                if fit is None
                else ((fit.R, fit.t) if method == "bi" else (fit.R_init, fit.t_init))
            )
            steps.append((R, t))
            er, et = errors(R, t, r0, t0) if R is not None else (np.inf, np.inf)
            records.append(
                {
                    "pair": i,
                    "method": method,
                    "matches": len(xy),
                    "rotation_deg": er,
                    "translation_deg": et,
                    "axis": fit.axis if fit and method == "bi" else "",
                    "stop": fit.best.stop if fit and method == "bi" else "",
                }
            )
    write_csv(args.out / "pairs.csv", records)
    for method, steps in tracks.items():
        group = [r for r in records if r["method"] == method]
        e = np.array([[r["rotation_deg"], r["translation_deg"]] for r in group])
        good = np.isfinite(e).all(axis=1)
        means = e[good].mean(axis=0) if good.any() else ("", "")
        row = {
            "method": method,
            "count": len(e),
            "failed": int(sum(~good)),
            "limits": sum(r["stop"] == "limit" for r in group),
            "rotation_deg": means[0],
            "translation_deg": means[1],
            **auc(e.max(axis=1)),
        }
        if task == "vo":
            row.update(
                dict.fromkeys(
                    [
                        "ate_m",
                        "scale",
                        "segments",
                        "rotation_deg_per_100m",
                        "translation_percent",
                    ],
                    "",
                )
            )
            if good.all():
                poses = from_relative(steps)
                aligned, stats = trajectory_errors(poses, truth)
                row.update(stats)
                for label, data in (("unit", poses), ("aligned", aligned)):
                    np.savetxt(
                        args.out / f"{method}_{label}.txt",
                        data[:, :3, :].reshape(-1, 12),
                        fmt="%.10g",
                    )
        else:
            row.update(
                dict.fromkeys(
                    ["r_x_rad", "r_y_rad", "r_z_rad", "t_x_mm", "t_y_mm", "t_z_mm"], ""
                )
            )
        if task == "stereo" and good.any():
            rotations, translations = zip(*(s for s, g in zip(steps, good) if g))
            dr = np.abs([cv2.Rodrigues(R)[0].ravel() for R in rotations]).mean(axis=0)
            dt = (
                np.abs(
                    np.asarray(translations) * np.linalg.norm(baseline) - baseline
                ).mean(axis=0)
                * 1e3
            )
            row.update({f"r_{a}_rad": v for a, v in zip("xyz", dr)})
            row.update({f"t_{a}_mm": v for a, v in zip("xyz", dt)})
        totals.append(row)
        print(row)
    write_csv(args.out / "summary.csv", totals)


if __name__ == "__main__":
    main()
