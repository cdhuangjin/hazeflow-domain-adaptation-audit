"""Recreate the pilot montages and the whole-image saturation figure."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_image(row, roots, allow_output_drift):
    path = roots[row["root"]] / row["path"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        if row["root"] != "legacy" or not allow_output_drift:
            raise ValueError(f"Hash mismatch: {path}")
        print(f"Regenerated model output has a different file hash: {path}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode: {path}")
    if row["resize"]:
        size = row["resize"]
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def render_montage(spec, roots, output, allow_output_drift):
    width, height = spec["cell_wh"]
    header = spec["header"]
    canvas = Image.new("RGB", (width * len(spec["columns"]),
                               header + len(spec["rows"]) * (height + header)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for col, label in enumerate(spec["columns"]):
        draw.text((col * width + spec["header_inset"], 8), label, fill="black", font=font)
    for row, item in enumerate(spec["rows"]):
        y = header + row * (height + header)
        for col, source in enumerate(item["tiles"]):
            if source is None:
                continue
            image = verified_image(source, roots, allow_output_drift)
            if spec["crop"]:
                image = image.crop(spec["crop"])
            tile = image.resize((width, height), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * width, y))
            draw.text((col * width + 5, y + height + spec["id_inset"]),
                      item["label"], fill="black", font=font)
    canvas.save(output)


def plot_saturation(results, output):
    data = read_json(results / "saturation_and_dcp.json")["saturation"]
    labels = ["Input", "Original N=1", "Pure-GT N=1", "Distilled N=1"]
    samples = [data["input"]["per_image"], data["baseline_n1"]["per_seed"]["fixed"]["per_image"]]
    for arm in ("pure", "distill"):
        samples.append(np.mean([data[arm]["per_seed"][str(seed)]["per_image"]
                                for seed in (17, 42, 2026)], axis=0))
    fig, ax = plt.subplots(figsize=(7.8, 4.7), layout="constrained")
    for j in range(10):
        ax.plot(range(4), [series[j] for series in samples], color="0.75",
                linewidth=.7, alpha=.7, zorder=1)
    for i, values in enumerate(samples):
        ax.scatter(np.full(10, i), values, s=25, alpha=.7, zorder=2)
        ax.scatter(i, np.mean(values), marker="D", s=55, color="black", zorder=3)
    ax.set_xticks(range(4), labels)
    ax.set_ylabel("Mean HSV saturation per image [0, 1]")
    ax.set_title("RTTS: whole-image saturation, 512 × 512 (n = 10)")
    ax.text(.01, .01, "Dots: images; black diamonds: means; adapted outputs averaged over 3 seeds.\n"
            "No sky masks or paired ground truth; saturation is descriptive.", transform=ax.transAxes,
            fontsize=8, va="bottom")
    ax.set_ylim(bottom=0)
    # The archived figure was laid out first for PNG and then exported as PDF.
    fig.savefig(io.BytesIO(), format="png", dpi=200)
    fig.savefig(output / "rtts_whole_image_saturation.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--legacy-dir", type=Path, help="Lawfully obtained pilot outputs")
    parser.add_argument("--nh20", type=Path, help="NH-HAZE 2020 root")
    parser.add_argument("--rtts", type=Path, help="RTTS image folder")
    parser.add_argument("--allow-output-hash-drift", action="store_true",
                        help="Use locally regenerated model outputs that differ bitwise")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_saturation(args.results, args.output)
    if any((args.legacy_dir, args.nh20, args.rtts)):
        if not all((args.legacy_dir, args.nh20, args.rtts)):
            parser.error("The legacy montages require --legacy-dir, --nh20 and --rtts")
        roots = {"legacy": args.legacy_dir, "nh20": args.nh20, "rtts": args.rtts}
        for name, spec in read_json(args.results / "legacy_figure_inputs.json").items():
            render_montage(spec, roots, args.output / name, args.allow_output_hash_drift)


if __name__ == "__main__":
    main()
