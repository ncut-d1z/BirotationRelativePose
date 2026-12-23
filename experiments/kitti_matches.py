"""Generate reusable KITTI pair matches, without reading any ground truth."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from experiments.pairs import read_image, restore


@lru_cache(maxsize=1)
def network(name, weights, device):
    import torch

    from experiments.matching import model

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return model(name, weights, device)


def process(task):
    args, index, first, second = task
    output = args.out / f"{index:06d}.npy"
    if args.resume and output.is_file():
        return
    from experiments.matching import correspondences

    matcher = network(args.matcher, args.weights, args.device)
    a, A = read_image(first, 0, args.size)
    b, B = read_image(second, 0, args.size)
    x, y = correspondences(matcher, args.matcher, a, b, args.device)
    tmp = output.with_suffix(".tmp.npy")
    np.save(tmp, np.column_stack([restore(x, A), restore(y, B)]))
    tmp.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--task", choices=["stereo", "vo"], required=True)
    parser.add_argument("--matcher", choices=["loftr", "lightglue"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--weights", type=Path, default=Path("data/weights"))
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse only if dataset and all matcher settings are unchanged",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    left = sorted((args.sequence / "image_0").glob("*.png"))
    right = (
        sorted((args.sequence / "image_1").glob("*.png"))
        if args.task == "stereo"
        else left[1:]
    )
    if not right or (args.task == "stereo" and len(left) != len(right)):
        parser.error("missing or inconsistent KITTI image directories")
    tasks = []
    for i, (a, b) in enumerate(zip(left, right)):
        if int(a.stem) != i or int(b.stem) != i + int(args.task == "vo"):
            parser.error("expected consecutive frames from zero")
        tasks.append((args, i, a, b))
    # Process the first pair before workers start to populate the weight cache.
    process(tasks[0])
    if args.jobs == 1:
        for task in tasks[1:]:
            process(task)
    else:
        import multiprocessing as mp

        with ProcessPoolExecutor(
            max_workers=args.jobs, mp_context=mp.get_context("spawn")
        ) as pool:
            for i, _ in enumerate(pool.map(process, tasks[1:]), start=2):
                if i % 20 == 0:
                    print(i, len(tasks), flush=True)


if __name__ == "__main__":
    main()
