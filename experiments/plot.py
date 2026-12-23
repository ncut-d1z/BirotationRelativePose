"""Plot the measured Fig. 7 sweeps and optionally KITTI position errors."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from experiments.kitti import read_poses

COLORS = {"five": "#B75A23", "bi": "#006E83"}
LABELS = {"five": "Five-point RANSAC", "bi": "Birotation"}
mpl.rcParams.update(
    {
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9eaeb7",
        "axes.labelcolor": "#263845",
        "xtick.color": "#425664",
        "ytick.color": "#425664",
        "text.color": "#132D3F",
        "svg.fonttype": "none",
        "svg.hashsalt": "birotation",
    }
)


def finish(fig, axes, title, subtitle, out):
    for ax in np.ravel(axes):
        ax.grid(axis="y", color="#dae3e8", linewidth=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.margins(x=0.015)
        ax.set_ylim(bottom=0)
    fig.text(0.073, 0.94, title, fontsize=18, weight="bold")
    fig.text(0.073, 0.89, subtitle, fontsize=10, color="#495E6D")
    fig.legend(
        *np.ravel(axes)[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.978),
        frameon=False,
    )
    fig.tight_layout(rect=(0.015, 0.01, 0.99, 0.865), w_pad=2.2, h_pad=2.3)
    fig.savefig(out, metadata={"Date": None})
    plt.close(fig)
    if Path(out).suffix == ".svg":
        text = Path(out).read_text(encoding="utf-8")
        Path(out).write_text(text.replace(" \n", "\n"), encoding="utf-8")


def robustness(path, out):
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    for k, suite in enumerate(("noise", "outliers")):
        for j, quantity in enumerate(("rotation", "translation")):
            ax = axes[k, j]
            ax.set_title(
                f"({chr(97 + 2 * k + j)})  {quantity.capitalize()} error (°)",
                loc="left",
                fontsize=12,
                pad=9,
                weight="bold",
            )
            ax.set_xlabel(
                "Noise standard deviation (px)" if k == 0 else "Outlier fraction",
                labelpad=7,
            )
            for method, color in COLORS.items():
                group = [
                    r for r in rows if r["suite"] == suite and r["method"] == method
                ]
                ax.plot(
                    [float(r["level"]) for r in group],
                    [float(r[quantity + "_deg"] or "nan") for r in group],
                    lw=1.65,
                    color=color,
                    label=LABELS[method],
                )
            if k:
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    finish(
        fig,
        axes,
        "Relative pose under noisy matches",
        "Independent simulation   /   Mean angular error per level   /   200 correspondences per pair",
        out,
    )


def trajectory(path, truth, out):
    ref = read_poses(truth)[:, :3, 3]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    for ax, name, label in zip(
        axes, ("loftr", "lightglue"), ("LoFTR", "SIFT + LightGlue")
    ):
        ax.set_title(label, loc="left", weight="bold", fontsize=12)
        for method, color in COLORS.items():
            est = read_poses(path / f"{name}-vo" / f"{method}_aligned.txt")[:, :3, 3]
            ax.plot(
                np.linalg.norm(est - ref, axis=1),
                color=color,
                lw=1.8,
                label=LABELS[method],
            )
        ax.set_xlabel("Frame")
        ax.set_ylabel("Position error (m)")
    high = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0, high)
    finish(
        fig,
        axes,
        "Monocular trajectory error",
        "KITTI odometry   /   Unit translation steps   /   One similarity alignment per trajectory",
        out,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--kitti", type=Path)
    parser.add_argument("--poses", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    robustness(args.summary, args.out / "robustness.svg")
    if args.kitti:
        if not args.poses:
            parser.error("--poses is required with --kitti")
        trajectory(args.kitti, args.poses, args.out / "trajectory.svg")
