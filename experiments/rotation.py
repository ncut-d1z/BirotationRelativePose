"""Table III analogue. Warp real calibrated images with a known rotation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from birotation import PoseError, estimate
from birotation.geometry import exp
from birotation.metrics import auc, errors
from experiments.kitti import calibration
from experiments.kitti_matches import network
from experiments.pairs import read_image, restore
from experiments.synthetic import unit, write_csv


def homography_rotation(p, q, K):
    """Project the calibrated image homography to SO(3)."""
    H, _ = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
    if H is None:
        raise PoseError("no homography")
    M = np.linalg.solve(K, H @ K)
    U, _, Vt = np.linalg.svd(M if np.linalg.det(M) >= 0 else -M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def evaluate(task):
    from experiments.matching import correspondences

    args, path, K, limit = task
    index = int(path.stem)
    rng = np.random.default_rng([args.seed, index, limit])
    truth = exp(unit(rng) * np.deg2rad(rng.uniform(0, limit)))
    image, M = read_image(path, 0, args.size)
    k = np.linalg.solve(M, K)
    H = k @ truth @ np.linalg.inv(k)
    target = cv2.warpPerspective(image, H, image.shape[::-1])
    matcher = network(args.matcher, args.weights, args.device)
    x, y = correspondences(matcher, args.matcher, image, target, args.device)
    p, q = restore(x, M), restore(y, M)
    rotations = {}
    stop = ""
    if len(x) >= 5:
        try:
            fit = estimate(p, q, K, rotation_only=True)
            rotations["five"] = fit.R_init
            rotations["bi"] = fit.R
            stop = fit.best.stop
        except PoseError:
            pass
    if len(x) >= 4:
        try:
            rotations["homography"] = homography_rotation(p, q, K)
        except (PoseError, cv2.error):
            pass
    return [
        {
            "frame": index,
            "limit_deg": limit,
            "method": m,
            "matches": len(x),
            "rotation_deg": errors(rotations[m], None, truth, None)[0]
            if m in rotations
            else np.inf,
            "stop": stop if m == "bi" else "",
        }
        for m in ("five", "bi", "homography")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matcher", choices=["loftr", "lightglue"], required=True)
    parser.add_argument("--weights", type=Path, default=Path("data/weights"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=250502025)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    images = sorted((args.sequence / "image_0").glob("*.png"))
    if not images or min(args.stride, args.jobs) < 1:
        parser.error("expected images, positive jobs and stride")
    K = calibration(args.sequence / "calib.txt")[0]
    limits = (5, 10, 15)
    tasks = [
        (args, path, K, limit) for path in images[:: args.stride] for limit in limits
    ]
    records = evaluate(tasks[0])
    if args.jobs == 1:
        for task in tasks[1:]:
            records.extend(evaluate(task))
    else:
        import multiprocessing as mp

        with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as pool:
            for i, rows in enumerate(pool.map(evaluate, tasks[1:]), start=2):
                records.extend(rows)
                if i % 20 == 0:
                    print(i, len(tasks), flush=True)
    write_csv(args.out / "pairs.csv", records)
    totals = []
    for limit in limits:
        for method in ("five", "bi", "homography"):
            subset = [
                r for r in records if r["limit_deg"] == limit and r["method"] == method
            ]
            er = np.array([r["rotation_deg"] for r in subset])
            valid = np.isfinite(er)
            totals.append(
                {
                    "limit_deg": limit,
                    "method": method,
                    "count": len(er),
                    "failed": int(sum(~valid)),
                    "limits": sum(r["stop"] == "limit" for r in subset),
                    "rotation_deg": er[valid].mean() if valid.any() else "",
                    **auc(er),
                }
            )
    write_csv(args.out / "summary.csv", totals)


if __name__ == "__main__":
    main()
