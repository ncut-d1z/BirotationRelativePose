"""Estimate pose from CSV matches and JSON calibration."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import WEIGHTS, PoseError, estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", type=Path, help="N x 4, u1,v1,u2,v2, no header")
    parser.add_argument(
        "camera", type=Path, help="JSON with K1 and optionally K2, R_init and t_init"
    )
    parser.add_argument("--method", choices=["five", "eight", "magsac"], default="five")
    parser.add_argument("--preset", choices=WEIGHTS, default="general")
    parser.add_argument("--threshold-px", type=float, default=1.0)
    parser.add_argument("--axes", default="XYZ")
    parser.add_argument("--metric", choices=["angle", "ratio"], default="angle")
    parser.add_argument(
        "--rule", choices=["quartile", "iqr", "none"], default="quartile"
    )
    parser.add_argument("--check-four", action="store_true")
    parser.add_argument("--rotation-only", action="store_true")
    args = parser.parse_args()
    try:
        xy = np.loadtxt(args.matches, delimiter=",", ndmin=2)
        if xy.shape[1] != 4:
            raise ValueError("CSV must have four columns")
        config = json.loads(args.camera.read_text())
        initial = None
        if "R_init" in config or "t_init" in config:
            initial = config["R_init"], config["t_init"]
        pose = estimate(
            xy[:, :2],
            xy[:, 2:],
            config["K1"],
            config.get("K2"),
            initial=initial,
            method=args.method,
            threshold_px=args.threshold_px,
            beta=WEIGHTS[args.preset],
            axes=args.axes,
            metric=args.metric,
            rule=args.rule,
            check_four=args.check_four,
            rotation_only=args.rotation_only,
        )
    except (OSError, ValueError, TypeError, KeyError, PoseError) as exc:
        parser.error(str(exc))
    report = {
        "R": pose.R,
        "t": pose.t,
        "E": pose.E,
        "axis": pose.axis,
        "R_init": pose.R_init,
        "t_init": pose.t_init,
        "fits": {
            f.axis: {
                "R1": f.R1,
                "R2": f.R2,
                "steps": f.steps,
                "cost": f.cost,
                "stop": f.stop,
                "inliers": int(f.mask.sum()),
            }
            for f in pose.fits
        },
    }
    print(
        json.dumps(report, indent=2, default=lambda obj: obj.tolist(), allow_nan=False)
    )


if __name__ == "__main__":
    main()
