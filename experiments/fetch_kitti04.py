"""Fetch the pinned 271-frame KITTI 04 sample and its public evaluation poses."""

import argparse
import hashlib
import io
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

MIRROR = (
    "https://huggingface.co/datasets/yujie2696/kitti_odometry_04/resolve/"
    "3871e0e968649f4b70d5e4b0dee40a8c2990333b/"
)
POSES = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip"
IMAGES_SHA = "893d7675b819feae21d0b75189c683c2cf74c6a827c162c861b7441d0549b7e3"
POSE_SHA = "4e1e0a630543706d76904b45f6ee2dbfa8b03b6e4319d6fc268ef302062806e1"


def download(url):
    for trial in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if trial == 2:
                raise
            time.sleep(2**trial)


def fetch(root, workers):
    folder = root / "sequences" / "04"
    names = ["calib.txt"] + [
        f"image_{side}/{i:06d}.png" for side in range(2) for i in range(271)
    ]

    def image_digest(name):
        path = folder / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            data = download(MIRROR + name)
            with path.open("xb") as f:
                f.write(data)
        return hashlib.sha256(path.read_bytes()).digest()

    digest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, h in enumerate(pool.map(image_digest, names), 1):
            digest.update(h)
            if i % 50 == 0:
                print(i, len(names), flush=True)
    if digest.hexdigest() != IMAGES_SHA:
        raise ValueError(f"unexpected image or calibration bytes under {folder}")
    pose = root / "poses" / "04.txt"
    if not pose.exists():
        with ZipFile(io.BytesIO(download(POSES))) as archive:
            data = archive.read("dataset/poses/04.txt")
        if hashlib.sha256(data).hexdigest() != POSE_SHA:
            raise ValueError("unexpected ground truth")
        pose.parent.mkdir(parents=True, exist_ok=True)
        with pose.open("xb") as f:
            f.write(data)
    if hashlib.sha256(pose.read_bytes()).hexdigest() != POSE_SHA:
        raise ValueError(f"unexpected ground truth at {pose}")
    print(f"Verified {folder} and {pose}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    fetch(args.root, args.workers)
