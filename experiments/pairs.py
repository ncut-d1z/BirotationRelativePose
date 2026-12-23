"""Run tables I, II, VI, VII protocols on SuperGlue-format calibrated image pairs."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from birotation import PoseError, estimate
from birotation.metrics import auc, errors
from experiments.synthetic import write_csv


def read_image(path, rotation, size):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise FileNotFoundError(path)
    h, w = im.shape
    W, H = [max(8, round(s * size / max(h, w) / 8) * 8) for s in (w, h)]
    small = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    # Map matches back to the original unrotated sensor and calibration.
    rotations = [
        np.eye(3),
        np.array([[0, -1, W - 1], [1, 0, 0], [0, 0, 1]]),
        np.array([[-1, 0, W - 1], [0, -1, H - 1], [0, 0, 1]]),
        np.array([[0, 1, 0], [-1, 0, H - 1], [0, 0, 1]]),
    ]
    resize = np.array(
        [[w / W, 0, 0.5 * (w / W - 1)], [0, h / H, 0.5 * (h / H - 1)], [0, 0, 1.0]]
    )
    return np.ascontiguousarray(np.rot90(small, rotation)), resize @ rotations[rotation]


def restore(xy, M):
    return xy @ M[:2, :2].T + M[:2, 2]


def score(p, q, K1, K2, R, t):
    # The paper does not specify how to share initialization across ablations.
    # Here each metric receives exactly the same five-point seed.
    rows = {}
    for method in ("five", "eight", "magsac"):
        if len(p) < (8 if method == "eight" else 5):
            continue
        try:
            fit = estimate(p, q, K1, K2, method=method)
            rows[method] = errors(fit.R_init, fit.t_init, R, t)
            rows[method + "+bi"] = errors(fit.R, fit.t, R, t)
            if method == "five":
                raw = estimate(
                    p,
                    q,
                    K1,
                    K2,
                    initial=None if fit.t_init is None else (fit.R_init, fit.t_init),
                    metric="ratio",
                )
                rows["five+ratio"] = errors(raw.R, raw.t, R, t)
        except PoseError:
            continue
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/scannet"))
    parser.add_argument(
        "--matcher", choices=["loftr", "lightglue", "both"], default="both"
    )
    parser.add_argument("--weights", type=Path, default=Path("data/weights"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--size", type=int, default=640, help="long side before matching"
    )
    args = parser.parse_args()
    import torch

    from experiments.matching import correspondences, model

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    lines = [
        line.split() for line in args.pairs.read_text().splitlines() if line.strip()
    ]
    if not lines or any(len(row) != 38 for row in lines):
        parser.error("expected pairs with two camera matrices and 4x4 ground truth")
    records, totals = [], []
    for name in ["loftr", "lightglue"] if args.matcher == "both" else [args.matcher]:
        matcher = model(name, args.weights, args.device)
        methods = [
            "five",
            "five+bi",
            "five+ratio",
            "eight",
            "eight+bi",
            "magsac",
            "magsac+bi",
        ]
        for i, row in enumerate(lines):
            first, M1 = read_image(args.images / row[0], int(row[2]), args.size)
            second, M2 = read_image(args.images / row[1], int(row[3]), args.size)
            k1, k2 = np.array(row[4:22], float).reshape(2, 3, 3)
            T = np.array(row[22:], float).reshape(4, 4)
            x, y = correspondences(matcher, name, first, second, args.device)
            p, q = restore(x, M1), restore(y, M2)
            result = score(p, q, k1, k2, T[:3, :3], T[:3, 3])
            print(name, i + 1, len(lines), len(x), result.get("five+bi"), flush=True)
            for method in methods:
                er, et = result.get(method, (np.inf, np.inf))
                records.append(
                    {
                        "matcher": name,
                        "pair": i,
                        "matches": len(x),
                        "method": method,
                        "rotation_deg": er,
                        "translation_deg": et,
                    }
                )
        for method in methods:
            e = [
                max(r["rotation_deg"], r["translation_deg"] or 0.0)
                for r in records
                if r["matcher"] == name and r["method"] == method
            ]
            totals.append(
                {
                    "matcher": name,
                    "method": method,
                    "count": len(e),
                    "failed": int(np.isinf(e).sum()),
                    **auc(e),
                }
            )
        write_csv(args.out / "pairs.csv", records)
        write_csv(args.out / "summary.csv", totals)


if __name__ == "__main__":
    main()
