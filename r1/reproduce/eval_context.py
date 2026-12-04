"""Recreate the frozen paired DCP or official FFA-Net comparison."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

import cv2
import numpy as np
from skimage.metrics import structural_similarity


FFA_WEIGHT_SHA = "1c80e4ad4f4e8ae82ca773b66cbe47fd85ea78375e0a7f503b2585ed54da7723"
FFA_SOURCE_SHA = "7b924413f7aa1302578491dd705db5a6626835bb8f6f7b7ad688646b9da07056"


def sha_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_rgb(path, sha256):
    path = Path(path)
    if sha_file(path) != sha256:
        raise ValueError(f"Input hash mismatch: {path}")
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Invalid input image: {path}")
    resized = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def guided_filter(guide, source, radius=30, eps=1e-3):
    kernel = (2 * radius + 1, 2 * radius + 1)
    def blur(image):
        return cv2.boxFilter(image, -1, kernel, normalize=True, borderType=cv2.BORDER_REFLECT)
    mean_guide = blur(guide)
    mean_source = blur(source)
    covariance = blur(guide * source) - mean_guide * mean_source
    variance = blur(guide * guide) - mean_guide * mean_guide
    slope = covariance / (variance + eps)
    intercept = mean_source - slope * mean_guide
    return blur(slope) * guide + blur(intercept)


def dcp(image):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_channel = cv2.erode(np.min(image, axis=2), kernel)
    candidate_count = max(1, int(dark_channel.size * .001))
    candidates = np.argpartition(dark_channel.ravel(), -candidate_count)[-candidate_count:]
    pixels = image.reshape(-1, 3)
    atmosphere = np.maximum(pixels[candidates[np.argmax(pixels[candidates].sum(axis=1))]], 1e-3)
    raw = 1 - .95 * cv2.erode(np.min(image / atmosphere, axis=2), kernel)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    transmission = np.clip(guided_filter(gray, raw), .1, 1)
    return np.clip((image - atmosphere) / transmission[:, :, None] + atmosphere, 0, 1)


def create_ffa(source, weights):
    import torch
    if sha_file(source) != FFA_SOURCE_SHA or sha_file(weights) != FFA_WEIGHT_SHA:
        raise ValueError("FFA source or official OTS checkpoint differs from the frozen comparison")
    spec = importlib.util.spec_from_file_location("official_ffa", source)
    network = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(network)
    torch.set_num_threads(4)
    model = network.FFA(gps=3, blocks=19)
    with torch.serialization.safe_globals([
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype, type(np.dtype(np.float64)),
    ]):
        state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state["model"].items()})
    model.eval()
    mean = torch.tensor([.64, .60, .58])[None, :, None, None]
    std = torch.tensor([.14, .15, .152])[None, :, None, None]

    def infer(image):
        tensor = torch.from_numpy(image).permute(2, 0, 1)[None]
        with torch.inference_mode():
            return model((tensor - mean) / std).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    return infer


def evaluate(infer, manifest, output):
    rows = []
    for row in json.loads(manifest.read_text(encoding="utf-8"))["records"]:
        prediction = infer(read_rgb(row["hazy"], row["hazy_sha256"]))
        gt = read_rgb(row["gt"], row["gt_sha256"])
        mse = float(np.mean((prediction - gt) ** 2))
        scores = {
            "psnr": float(-10 * np.log10(max(mse, 1e-12))),
            "ssim": float(structural_similarity(prediction, gt, channel_axis=2, data_range=1.0)),
        }
        rows.append({"id": row["id"], "scores": scores})
        pixels = np.uint8(np.clip(prediction * 255 + .5, 0, 255))
        success, encoded = cv2.imencode(".png", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        if not success:
            raise RuntimeError("Could not encode output PNG")
        (output / f"{row['id']:03d}.png").write_bytes(encoded.tobytes())
    return {
        "count": len(rows),
        "means": {key: statistics.mean(row["scores"][key] for row in rows)
                  for key in ("psnr", "ssim")},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("dcp", "ffa"))
    parser.add_argument("--manifests", required=True, type=Path, help="Directory with val.json, test.json, nh21.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ffa-source", type=Path)
    parser.add_argument("--ffa-weights", type=Path)
    args = parser.parse_args()
    if args.arm == "ffa" and not all((args.ffa_source, args.ffa_weights)):
        parser.error("FFA-Net requires --ffa-source and --ffa-weights")
    infer = dcp if args.arm == "dcp" else create_ffa(args.ffa_source, args.ffa_weights)
    results = {}
    for split in ("val", "test", "nh21"):
        destination = args.output / split
        destination.mkdir(parents=True, exist_ok=False)
        results[split] = evaluate(infer, args.manifests / f"{split}.json", destination)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
