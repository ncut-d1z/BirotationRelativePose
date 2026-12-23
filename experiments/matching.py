"""Optional neural matchers from section IV-A1. No weights in the repository."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from kornia.feature import LightGlue, LoFTR

MODELS = {
    "loftr": (
        "https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt",
        "21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec",
    ),
    "lightglue": (
        "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth",
        "5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0",
    ),
}


def model(name, directory, device):
    url, digest = MODELS[name]
    path = Path(directory) / url.split("/")[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"checkpoint checksum mismatch at {path}")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if name == "loftr":
        matcher = LoFTR(pretrained=None)
        matcher.load_state_dict(weights["state_dict"])
    else:
        matcher = LightGlue(features=None, input_dim=128, add_scale_ori=True)
        # Kornia computes this buffer at construction time.
        weights.setdefault("confidence_thresholds", matcher.confidence_thresholds)
        matcher.load_state_dict(weights)
    return matcher.eval().to(device)


def sift(image, device):
    key, desc = cv2.SIFT_create(
        nfeatures=2048, contrastThreshold=0.01
    ).detectAndCompute(image, None)
    if not key:
        return None
    xy = np.array([k.pt for k in key], np.float32)
    scale = np.array([k.size for k in key], np.float32)
    angle = np.deg2rad(np.array([k.angle for k in key], np.float32))
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-8))
    features = {
        "keypoints": xy,
        "scales": scale,
        "oris": angle,
        "descriptors": desc,
        "image_size": np.array(image.shape[::-1], np.float32),
    }
    return {k: torch.from_numpy(v)[None].to(device) for k, v in features.items()}


@torch.inference_mode()
def correspondences(matcher, name, left, right, device):
    if name == "loftr":

        def tensor(im):
            return torch.from_numpy(im).to(device)[None, None].float() / 255.0

        out = matcher({"image0": tensor(left), "image1": tensor(right)})
        return out["keypoints0"].cpu().numpy(), out["keypoints1"].cpu().numpy()
    a, b = sift(left, device), sift(right, device)
    if a is None or b is None:
        return np.empty((0, 2)), np.empty((0, 2))
    match = matcher({"image0": a, "image1": b})["matches0"][0]
    valid = match >= 0
    return a["keypoints"][0, valid].cpu().numpy(), b["keypoints"][
        0, match[valid]
    ].cpu().numpy()
