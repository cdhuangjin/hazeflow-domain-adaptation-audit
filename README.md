# Empirical study of adaptation in HazeFlow dehazing

Research code and frozen **aggregate** results for a small exploratory comparison of an official one-step/three-step HazeFlow model, a paired ground-truth (Pure-GT) fine-tuning baseline, and a student additionally supervised by a fixed three-step teacher. The comparison does **not** establish that distillation beats direct supervision, that adaptation causes catastrophic forgetting, or that any dataset was unseen by the released checkpoint.

**Release status:** first public, path-portable research release. The original results were produced with separately archived research scripts. In the original local environment, this CLI passed input-hash checks, CPU single-image N=1 inference and N=3 teacher generation, one CPU optimization step for each training recipe, and the five-image CLAHE metric check. The CPU result on NH20 test image 51 was 13.689 dB versus 13.683 dB in the original GPU run, reflecting a small cross-device difference. A complete 400-step run and clean-environment installation have **not yet been independently validated**. Do not treat frozen metrics as independently reproduced until you rerun and audit them. This repository contains no dataset images, output images, teacher arrays, model weights, or author-specific filesystem paths.

## R2 reproducibility materials

The [`r2/`](r2/README.md) directory provides the verification scripts, scalar records, and locked environments for revision 2:

- **Locked environments with SHA-256 package hashes**: Windows x64 Conda specifications and pip hash locks for CPU (`r2/environment-cpu.yml`, `r2/win-py312.lock`), CUDA 13.0 (`r2/environment-cu130.yml`, `r2/win-cu130.lock`), and the isolated colour-adjustment environment (`r2/adjustments/env/`).
- **Read-only numerical checks** (Python 3.12 standard library, no images or weights required): run `verify.py`, `check_training.py`, `check_added_tables.py`, `check_examples.py`, and `ffa/check.py` from `r2/`.
- **Recorded diagnostics and summaries**: 1,200 training step errors and 40 target errors (`r2/training/`), 280 checkpoint parameter-gradient cosines, 70 native-to-512 rescored RTTS entries, exBeDDE and Waterloo IVC aggregate rating summaries, fitted controlled-adjustment threshold rules, and byte-verified per-image FFA-Net checks (`r2/ffa/`).

No dataset images, derived output images, participant-level raw rating workbooks, or model weight files are redistributed in this repository. See [`r2/README.md`](r2/README.md) for full instructions and verification boundaries.

## R1 comparison materials

The [R1 comparison archive](r1/comparison_outputs_r1.zip) contains the frozen data behind all manuscript figures and tables, the two quantitative figures, a SHA-256 inventory of the model outputs, and scripts for regenerating the figures and the additional experiments. See the [reproduction guide](r1/README.md) for the data, weights, commands and figure-to-file mapping. This revision adds a three-seed LPIPS coefficient sweep, a native-resolution comparison on ten RTTS images, a five-step teacher comparison and two 512-pixel visual risk cases.

The public packet provides figure metrics, input identities and crop coordinates for the photographic comparisons. Recreate those panels locally from data and weights obtained under the original providers' terms. The companion archive of derived images remains with the authors for manuscript review. The new measurements were verified locally. A complete independent rerun remains to be validated.

## Study and provenance

- Official upstream: [cloor/HazeFlow](https://github.com/cloor/HazeFlow), commit `1135342bb53a8daf86619aae4d4148677197a649`. The research environment applied `hazeflow-compatibility.patch` to defer loading an unused FIR CUDA operator. This patch is specific to the released `fir=False` configuration.
- Official checkpoint: use the download linked by the upstream README. SHA-256: `c9cbc3cf5bff8a2fbcfcb04cc4a2e26c0f412d34b3c9161b51ff7bf711e5ca68`. Original checkpoint training-data exposure is not established.
- NH-HAZE 2020: the PHATNet-author redistribution, with custom IDs 01–40 for supervised fine-tuning, 41–50 for internal validation and test-directory IDs 51–55 for exploratory evaluation. Source: [PHATNet](https://github.com/pp00704831/PHATNet). The custom 40/10 split is not the original challenge split; test images were repeatedly examined during development.
- NH-HAZE 2021: the same redistribution, fixed IDs 041–045. RTTS: `fuhao7i/RTTS` snapshot `6f5aaf4031975a6016157f144e5b373a8ba6f392`, lexicographic first ten filenames. `results/input_hashes.json` records file identities without machine-specific paths. Dataset permissions and licenses are controlled by their respective providers. No data are redistributed here.
- The initial pilot used seed `17` and 128×128 inputs. A follow-up used 256×256 training and paired evaluation with seeds `17`, `42`, and `2026`, and evaluated RTTS at 512×512. Both used 400 training steps, batch size one, Adam `1e-5`, gradient clipping at 1, full-parameter updates, and matched sample order within each seed. Exact input identities and software/hardware differences matter.
- GT-only objective: `0.5*MSE(student,GT) + 0.1*LPIPS_VGG(student,GT)`. Distilled objective: the same GT objective plus `0.5*MSE(student,teacher_N3)`. The teacher supplies its final output only; intermediate trajectories are not supervised. Both recipes use paired clean GT.
- `results/frozen_metrics.json` records original aggregate observations, not rerun claims. Sample sizes are small; test images were previously examined; BRISQUE/FADE are no-reference proxy metrics and use Python implementations.

## Environment

Original study environment: Windows, Python 3.12, NVIDIA RTX 5060 8 GB, PyTorch `2.13.0+cu130`, torchvision `0.28.0+cu130`, BF16 autocast for model training. Install an appropriate compatible PyTorch/torchvision CUDA build first, followed by `pip install -r requirements-study.txt`. These pinned study-package versions reflect the observed environment; the particular PyTorch build and all transitive dependencies may not be obtainable identically on another machine. Do not assume upstream's old `requirements.txt` is compatible with this environment without checking. The study uses `lpips` VGG weights; torchvision may download them on first use. Cache weights outside the repository and follow their terms.

The reference code needs the separately cloned HazeFlow source; set `HF` to its repository root and `WEIGHTS` to the released checkpoint. Install the upstream repository's additional dependencies as needed. A clean-environment installation and a complete rerun remain to be validated. Windows PowerShell users should set equivalent environment variables and adapt shell syntax.

```bash
git clone https://github.com/cloor/HazeFlow.git
cd HazeFlow
git checkout 1135342bb53a8daf86619aae4d4148677197a649
git apply /path/to/hazeflow-compatibility.patch
cd /path/to/this-repository
python -m pip install -r requirements-study.txt
export HF=/path/to/HazeFlow
export WEIGHTS=/path/to/hazeflow.pth
export NH20=/path/to/NHHaze20
export NH21=/path/to/NHHaze21
export RTTS=/path/to/RTTS/JPEGImages
export WORK=/path/to/writable/results
```

Keep input data and pseudo-label caches in an appropriate dataset storage location; do not place them in the Git repository. The user is responsible for obtaining lawful access to datasets, checkpoints, VGG and BRISQUE model files.

## Prepare manifests

`prepare` records image paths and hashes locally. Do **not** publish the resulting manifest without first sanitizing local paths. The following commands expect the PHATNet-author folder names:

```bash
python study.py prepare --hazy-dir "$NH20/train/haze" --gt-dir "$NH20/train/gt" --hazy-pattern '{id:02}_hazy.png' --gt-pattern '{id:02}_GT.png' --start 1 --stop 40 --output "$WORK/train.json"
python study.py prepare --hazy-dir "$NH20/train/haze" --gt-dir "$NH20/train/gt" --hazy-pattern '{id:02}_hazy.png' --gt-pattern '{id:02}_GT.png' --start 41 --stop 50 --output "$WORK/val.json"
python study.py prepare --hazy-dir "$NH20/test/haze" --gt-dir "$NH20/test/gt" --hazy-pattern '{id:02}_hazy.png' --gt-pattern '{id:02}_GT.png' --start 51 --stop 55 --output "$WORK/test.json"
python study.py prepare --hazy-dir "$NH21/haze" --gt-dir "$NH21/gt" --hazy-pattern '{id:03}.png' --gt-pattern '{id:03}.png' --start 41 --stop 45 --output "$WORK/nh21.json"
python study.py prepare-rtts --hazy-dir "$RTTS" --glob '*.png' --output "$WORK/rtts.json"
```

Compare the manifest filenames and SHA-256 values with `results/input_hashes.json` before attempting to reproduce the reported metrics; a different redistribution, order, image decoding or split is a different experiment. The RTTS command selects the first ten matching files, and must be pointed at the exact `JPEGImages` directory with the documented snapshot.

## Teacher and training

Run the teacher once, then both training recipes from the official initialization. Output directories must not already exist for training; this avoids accidental overwrite. Training saves a checkpoint every 50 steps and a final model, but this initial release **does not implement resume**. Checkpoints contain optimizer/RNG state for later inspection.

```bash
python study.py teacher --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/train.json" --output "$WORK/teacher"
python study.py train --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/train.json" --recipe pure --output "$WORK/pure"
python study.py train --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/train.json" --recipe distill --teacher-dir "$WORK/teacher" --output "$WORK/distill"
```

These are full model training jobs. Add `--limit-steps 1` to either training command **only for a one-step smoke test**; the default is the full 400 steps. The original Pure-GT run encountered a CUDA error and resumed from step 150; code versions, CUDA libraries, batch execution and shared-device contention may affect reproducibility. The original study cached full-precision teacher outputs, not PNGs.

## Evaluation

The same entry point evaluates paired data and computes PSNR/SSIM on float RGB outputs. For original HazeFlow omit `--model` and set `--steps 1` or `3`; for fine-tuned models use `--model` and `--steps 1`. Repeat for `$WORK/test.json` and `$WORK/nh21.json` with fresh output directories.

```bash
python study.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/val.json" --steps 1 --output "$WORK/eval_val_n1"
python study.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/val.json" --steps 3 --output "$WORK/eval_val_n3"
python study.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/val.json" --model "$WORK/pure/model_final.pth" --steps 1 --output "$WORK/eval_val_pure"
python study.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/val.json" --model "$WORK/distill/model_final.pth" --steps 1 --output "$WORK/eval_val_distill"
```

RTTS evaluation uses `brisque==0.2.0` and `fade-python==1.0.0`. Obtain the BRISQUE package's `models` directory containing `svm.txt` and `normalize.pickle` (check its installation and license); point `BRISQUE_DIR` to that directory. The compatibility shim in the code flattens one-element normalization values for current NumPy. Metrics are computed on rounded uint8 RGB outputs, as in the pilot.

```bash
export BRISQUE_DIR=/path/to/brisque/models
python study.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/rtts.json" --steps 1 --no-reference --brisque-model-dir "$BRISQUE_DIR" --output "$WORK/eval_rtts_n1"
python study.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/rtts.json" --steps 3 --no-reference --brisque-model-dir "$BRISQUE_DIR" --output "$WORK/eval_rtts_n3"
python study.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/rtts.json" --model "$WORK/distill/model_final.pth" --steps 1 --no-reference --brisque-model-dir "$BRISQUE_DIR" --output "$WORK/eval_rtts_distill"
python study.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/rtts.json" --model "$WORK/pure/model_final.pth" --steps 1 --no-reference --brisque-model-dir "$BRISQUE_DIR" --output "$WORK/eval_rtts_pure"
python clahe_eval.py --input "$WORK/eval_rtts_pure" --output "$WORK/eval_rtts_pure_clahe" --brisque-model-dir "$BRISQUE_DIR"
```

The CLAHE command only processes RTTS IDs 0–4 and writes separate outputs. Histogram clipping is not a guarantee of limited image contrast or improved color. The five-image and ten-image averages are different samples. No-reference scores do not prove over-enhancement or perceptual quality.

## Status, citation and licenses

### Three-seed, multi-resolution follow-up

`study_multires.py` is the code used for the 256/512 follow-up. It uses the same manifest preparation syntax as `study.py`, supports the `--size` and `--seed` flags, and automatically resumes an interrupted training run from `checkpoint_latest.pth` when the saved configuration matches. Model checkpoint and teacher-cache files must remain outside this repository. The original shared-GPU runs experienced cuDNN errors; affected runs resumed from their saved checkpoints. See `results/multi256_summary.json` for aggregate results. Its standard deviations are sample standard deviations across **three seed-specific image means**, not image-to-image deviations. Fixed pretrained baselines were run once and have no seed standard deviation. All three paired test subsets had already been examined in earlier experiments.

After preparing the manifests as above, the following POSIX shell commands generate the float32 teacher cache and the six 256-pixel models:

```bash
python study_multires.py teacher --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/train.json" --output "$WORK/teacher256" --size 256
for seed in 17 42 2026; do
  python study_multires.py train --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/train.json" --output "$WORK/pure256_s$seed" --size 256 --seed "$seed" --recipe pure
  python study_multires.py train --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/train.json" --output "$WORK/distill256_s$seed" --size 256 --seed "$seed" --recipe distill --teacher-dir "$WORK/teacher256"
done
```

Evaluate each fixed baseline once, and each adapted model at its corresponding seed. Replace `val` in the following with `test` or `nh21` for the other paired subsets:

```bash
for steps in 1 3; do
  python study_multires.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/val.json" --output "$WORK/val_n$steps" --size 256 --steps "$steps"
done
for seed in 17 42 2026; do
  for recipe in pure distill; do
    python study_multires.py eval --hazeflow-code "$HF" --weights "$WEIGHTS" --manifest "$WORK/val.json" --output "$WORK/val_${recipe}_s$seed" --size 256 --seed "$seed" --steps 1 --model "$WORK/${recipe}256_s$seed/model_final.pth"
  done
done
```

For RTTS, change the input manifest to `$WORK/rtts.json`, set `--size 512 --no-reference --brisque-model-dir "$BRISQUE_DIR"`, and use distinct output directories. These are square-resized inputs, not native-resolution evaluations. The exact 256/512 pipeline has been audited for the archived local run; a clean-environment end-to-end rerun remains unverified. Non-reference results do not directly establish visual quality, color accuracy, or a causal mechanism.

No paper has been published, and no trained weights or image archive have been released in this repository. A citation will be added if a manuscript becomes public. Cite the [HazeFlow paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Shin_HazeFlow_Revisit_Haze_Physical_Model_as_ODE_and_Non-Homogeneous_Haze_ICCV_2025_paper.pdf) and original dataset sources where appropriate.

Study code is under the MIT license in `LICENSE`. The separately obtained HazeFlow code has its own MIT license reproduced in `third_party/HazeFlow_LICENSE.txt`; other upstream files and weights may have additional conditions. These licenses do not grant rights to the third-party datasets or derived images.
