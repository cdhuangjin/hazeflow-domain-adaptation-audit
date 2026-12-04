"""Aggregate three-seed LPIPS results using per-image scores and exported RGB PNGs."""
import argparse
import json
from pathlib import Path
import statistics
import cv2
import numpy as np

SEEDS = (17, 42, 2026)
SPLITS = {"val": 10, "test": 5, "nh21": 5, "rtts": 10}

def load(path):
    return json.loads(path.read_text(encoding="utf8"))

def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf8")
    tmp.replace(path)

def summarize(history, runs_dir, output):
    results = {}
    for weight in (0.0,0.1,0.5):
        for split, n in SPLITS.items():
            runs = {}
            per_image = {}
            for seed in SEEDS:
                directory = (history/"eval"/f"{'rtts512' if split=='rtts' else split}_pure_s{seed}" if weight==0.1
                             else runs_dir/f"w{weight}_s{seed}"/"eval"/split)
                path = directory/"metrics.json"
                data = load(path)
                assert data["count"] == len(data["rows"]) == n
                metrics = {k:statistics.mean(x["scores"][k] for x in data["rows"]) for k in data["means"]}
                assert all(abs(metrics[k]-v)<1e-9 for k,v in data["means"].items())
                if split=="rtts":
                    sat=[]
                    for row in data["rows"]:
                        f = directory/f"{row['id']:03}.png"
                        bgr=cv2.imdecode(np.fromfile(f,dtype=np.uint8),cv2.IMREAD_COLOR).astype(np.float32)/255
                        sat.append(float(cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)[:,:,1].mean()))
                    metrics["saturation"]=statistics.mean(sat)
                per_image[str(seed)] = [
                    {"id": row["id"], **row["scores"], **({"saturation":sat[i]} if split=="rtts" else {})}
                    for i,row in enumerate(data["rows"])
                ]
                runs[str(seed)] = metrics
            results.setdefault(str(weight),{})[split]={"n_images":n,"per_seed":runs, "per_image":per_image,
                "mean":{k:statistics.mean(m[k] for m in runs.values()) for k in metrics},
                "sample_sd":{k:statistics.stdev(m[k] for m in runs.values()) for k in metrics}}
    save(output,{"mse_weight":0.5,"teacher_weight":0,"seeds":list(SEEDS),
        "aggregation":"Mean over images in each fixed subset, then mean and sample SD over seeds.",
        "reused_weight":0.1,"results":results})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True, help="Prior 3-seed study root (contains eval/).")
    parser.add_argument("--runs", type=Path, required=True, help="R1 runs folder containing w0.0_s17 etc.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.history, args.runs, args.output)
