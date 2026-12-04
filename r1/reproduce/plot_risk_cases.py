"""Measure and draw selected 512-pixel RTTS cases from existing outputs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as effects
import numpy as np
from brisque import BRISQUE
from pyfade import fade_array


ARMS = {
    "input": "Input",
    "baseline_n1": "Original $N=1$",
    "baseline_n3": "Original $N=3$",
    "distill_s17": "Distilled $N=1$",
    "pure_s17": "Pure-GT $N=1$",
}
CASES = {
    3: ((255, 38, 447, 166), "cloud bank"),
    8: ((172, 71, 364, 199), "skyline and reflections"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rgb(path, size=None):
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode {path}")
    if size is not None:
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def brisque_metric(model_dir):
    # LIBSVM's Windows build requires ASCII model filenames.
    model_names = ("svm.txt", "normalize.pickle")
    if not str(model_dir).isascii():
        with tempfile.TemporaryDirectory(prefix="rtts_brisque_") as temporary:
            checked_dir = Path(temporary)
            if not str(checked_dir).isascii():
                raise ValueError("Provide --brisque-model-dir with an ASCII-only path for LIBSVM")
            for filename in model_names:
                shutil.copyfile(model_dir / filename, checked_dir / filename)
            return brisque_metric(checked_dir)
    metric = BRISQUE(model_path={
        "svm": str(model_dir / model_names[0]),
        "normalize": str(model_dir / model_names[1]),
    })
    def flatten(values):
        return np.array([np.asarray(value).item() for value in values], dtype=float)
    low = flatten(metric.scale_params["min_"])
    high = flatten(metric.scale_params["max_"])
    metric.scale_features = lambda features: -1 + 2 * (flatten(features) - low) / (high - low)
    return metric


def measure(rgb, metric):
    hsv = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
    values = {
        "fade": float(fade_array(rgb)),
        "brisque": float(metric.score(rgb)),
        "saturation": float(hsv[:, :, 1].mean()),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"Non-finite metric: {values}")
    return values


def collect(args):
    records = json.loads(args.rtts_manifest.read_text(encoding="utf-8"))["records"]
    records = {row["id"]: row for row in records}
    if set(records) != set(range(10)):
        raise ValueError("Expected the fixed RTTS IDs 0 through 9")
    metric = brisque_metric(args.brisque_model_dir.resolve())
    cases = []
    selected_images = {}
    for case_id, record in sorted(records.items()):
        case = {"id": case_id, "panels": {}}
        input_path = Path(record["hazy"])
        if args.image_dir is not None:
            input_path = args.image_dir / input_path.name
        if sha256(input_path) != record["hazy_sha256"]:
            raise ValueError(f"Input hash mismatch for RTTS {case_id:03d}")
        case["input_filename"] = input_path.name
        if case_id in CASES:
            case["crop_xyxy"] = CASES[case_id][0]
            case["crop_description"] = CASES[case_id][1]
            selected_images[case_id] = {}
        for arm in ARMS:
            source_path = input_path
            if arm == "input":
                rgb = read_rgb(source_path, 512)
            else:
                output_dir = args.eval_root / f"rtts512_{arm}"
                source_path = output_dir / f"{case_id:03d}.png"
                rgb = read_rgb(source_path)
            if rgb.shape != (512, 512, 3):
                raise ValueError(f"Unexpected image dimensions: {source_path}")
            values = measure(rgb, metric)
            if arm != "input":
                prior_path = output_dir / f"{case_id:03d}.json"
                prior = json.loads(prior_path.read_text(encoding="utf-8"))["scores"]
                for name in ("fade", "brisque"):
                    if not math.isclose(values[name], prior[name], rel_tol=1e-5, abs_tol=1e-5):
                        raise ValueError(f"{name} disagrees with archived evaluation: {source_path}")
            panel = {"scores": values, "source_sha256": sha256(source_path)}
            case["panels"][arm] = panel
            if case_id in CASES:
                selected_images[case_id][arm] = rgb
                x0, y0, x1, y1 = CASES[case_id][0]
                rgb_crop = rgb[y0:y1, x0:x1]
                panel["crop_rgb_mean"] = [float(v) for v in rgb_crop.mean(axis=(0, 1))]
        cases.append(case)
    return cases, selected_images


def plot(cases, selected_images, output):
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.3, 6.7), facecolor="white")
    color = "#E69F00"
    for row, case in enumerate(c for c in cases if c["id"] in CASES):
        y = .935 - .475 * row
        fig.text(.012, y + .012, f"({chr(97 + row)})  RTTS {case['id']:03d}  •  {case['crop_description']}",
                 fontsize=10, weight="bold", va="bottom", color="#15191d")
        x0, y0, x1, y1 = case["crop_xyxy"]
        for col, (arm, title) in enumerate(ARMS.items()):
            x = .012 + .197 * col
            w = .183
            h = 7.3 * w / 6.7
            rgb = selected_images[case["id"]][arm]
            image_ax = fig.add_axes((x, y - h - .040, w, h))
            image_ax.imshow(rgb, interpolation="none")
            image_ax.set_axis_off()
            image_ax.set_title(title, fontsize=9.5, pad=3.2)
            rect = Rectangle((x0 - .5, y0 - .5), x1 - x0, y1 - y0,
                             color=color, linewidth=1.15, fill=False)
            rect.set_path_effects([effects.withStroke(linewidth=2.1, foreground="#202020")])
            image_ax.add_patch(rect)
            crop = rgb[y0:y1, x0:x1]
            crop_h = h * (y1 - y0) / (x1 - x0)
            crop_y = y - h - .051 - crop_h
            crop_ax = fig.add_axes((x, crop_y, w, crop_h))
            crop_ax.imshow(crop, interpolation="none")
            crop_ax.set_axis_off()
            border = Rectangle((0, 0), 1, 1, color=color, linewidth=1.2, fill=False,
                               transform=crop_ax.transAxes, clip_on=False)
            crop_ax.add_patch(border)
            scores = case["panels"][arm]["scores"]
            fig.text(
                x + w / 2, crop_y - .017,
                f"FADE {scores['fade']:.3f}   BRISQUE {scores['brisque']:.2f}\n"
                f"HSV saturation {scores['saturation']:.3f}",
                fontsize=7.0, color="#15191d", ha="center", va="top", linespacing=1.3,
            )
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtts-manifest", required=True, type=Path)
    parser.add_argument("--image-dir", type=Path, help="Optional override for relocated RTTS originals")
    parser.add_argument("--eval-root", required=True, type=Path)
    parser.add_argument("--brisque-model-dir", required=True, type=Path)
    parser.add_argument("--scores-out", required=True, type=Path)
    parser.add_argument("--figure-out", required=True, type=Path)
    args = parser.parse_args()
    cases, images = collect(args)
    summary = {
        "size": [512, 512],
        "seed": 17,
        "crop_coordinates": "x0, y0 inclusive; x1, y1 exclusive in resized-image pixels",
        "selection": (
            "Post hoc visual examples with lower FADE and higher BRISQUE for both adapted "
            "outputs versus Original N=1, and discernible differences in bright regions. "
            "These cases do not estimate the frequency of enhancement risk."
        ),
        "metrics": "FADE and BRISQUE on uint8 RGB; saturation is the image-wide OpenCV HSV float S mean.",
        "cases": cases,
    }
    args.scores_out.parent.mkdir(parents=True, exist_ok=True)
    args.figure_out.parent.mkdir(parents=True, exist_ok=True)
    args.scores_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot(cases, images, args.figure_out)


if __name__ == "__main__":
    main()
