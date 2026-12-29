"""Verify the two FFA-Net records and the six reported cells with Python 3.11+."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parent
TABLE = {"val": (10, "10.963", "0.4455"), "test": (5, "12.369", "0.4391"),
         "nh21": (5, "11.542", "0.5876")}

def check():
    if not __debug__:
        raise SystemExit("Run without -O.")
    for item in (BASE.parent/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, key = item.split(None, 1)
        if key.startswith("ffa/"):
            assert hashlib.sha256((BASE.parent/key).read_bytes()).hexdigest() == expected, key
    manifest = json.loads((BASE/"frozen_inputs.json").read_bytes())
    original = json.loads((BASE/"original.json").read_bytes())
    replay = json.loads((BASE/"comparison.json").read_bytes())
    with (BASE/"per_image.csv").open(encoding="utf-8-sig", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    assert replay["weights"] == manifest["expected_sha256"] == original["weights_sha256"]
    assert manifest["model_code"] == original["source_file_sha256"]
    assert manifest["evaluation"] == replay["evaluation"]
    assert len(pairs) == len(manifest["cases"]) == len(replay["differences"]) == 20
    assert replay["identical_png"] == 20 and replay["all_table_cells"]
    assert replay["max_abs_delta"] == dict(psnr=0, ssim=0)
    seen = set()
    for r, ref, diff in zip(pairs, manifest["cases"], replay["differences"], strict=True):
        key = (r["split"], int(r["image_id"]))
        assert key == (ref["split"], ref["id"]) == (diff["split"], diff["id"])
        assert key not in seen and key[0] in TABLE
        seen.add(key)
        assert diff["png_identical"] and diff["pixel_max"] == 0
        assert r["png_matches_original"] == r["png_matches_archive"] == "True"
        assert r["original_png_sha256"] == r["rerun_png_sha256"] == ref["png_sha256"]
        for metric, col in [("psnr","psnr_dB"), ("ssim","ssim")]:
            assert float(r["delta_"+col]) == diff["delta"][metric] == 0
            for record, tag in [(original,"original"), (replay,"rerun")]:
                entry = record["results"][key[0]]
                row, = [t for t in entry["rows"] if t["id"] == key[1]]
                assert row["scores"][metric] == float(r[tag+"_"+col]) == float(r["original_"+col])
    for split, (n, p, s) in TABLE.items():
        subset = [r for r in pairs if r["split"] == split]
        assert len(subset) == n
        for metric, col, cell in [("psnr","psnr_dB",p), ("ssim","ssim",s)]:
            mean = statistics.mean(float(r["rerun_"+col]) for r in subset)
            assert mean == original["results"][split]["means"][metric] == replay["results"][split]["means"][metric]
            assert format(mean, ".3f" if metric == "psnr" else ".4f") == cell
        print(split, n, p, s)
    print("FFA-Net OTS: 20 matching stored PNG hashes, 40 matching scores, 6 matching Table S5 cells.")

if __name__ == "__main__":
    check()
