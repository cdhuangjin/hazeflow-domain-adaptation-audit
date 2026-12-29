# Reproducibility files for the HazeFlow adaptation study

This archive accompanies the revised article. It contains scalar records, diagnostics and analysis scripts. The [study repository](https://github.com/cdhuangjin/hazeflow-domain-adaptation-audit) contains the earlier training and evaluation code, the input inventory and the [earlier comparison archive](https://github.com/cdhuangjin/hazeflow-domain-adaptation-audit/tree/main/r1). No image, participant-level file, network parameter or cached teacher output is included here.

## Check the numerical results without images

Extract to a fresh directory. Preserve the file bytes, especially line endings. Run each command in the extracted directory. The first three commands require only the Python 3.12 standard library. The remaining three use the locked libraries. The last two commands write new files, so use a new extraction for another run.

    python verify.py
    python check_training.py
    python check_added_tables.py
    python check_intervals.py
    python summarize.py
    python figures.py

The first checks file hashes, the selected cutoff, the matched proportions in Table S12, the training-image records in S14 and the counts in Table 1 and S15. The training and additional-table checks are explained below. The fourth regenerates all six paired bootstrap intervals from per-scene confusion counts. The fifth reconstructs grad_results.json and grid_results.json in the current script directory, reading results/ when new raw scores are absent. Compare with the archived files in results/. The sixth renders the archived Figure 1 and Figures S3 and S4 into plots/. It reads results/ even when other local runs exist.

The results directory contains the two original RTTS score files, a hash inventory, 70 regridded scores, 280 checkpoint measurements, 1,670 exBeDDE and 200 Waterloo IVC image scores, the corrected development selection and evaluation summaries, checks of sensitivity and three records from a clean CPU environment. The database authors' rank direction is essential. We use 1.0001 minus each exBeDDE stored rank. See the [authors' implementation](https://github.com/xiaofeng94/BeDDE-for-defogging/blob/master/Defogging_eval/assess_IQA_metric.m). Previously seen summaries with inverted ranks are excluded. The chosen cutoff requires a FADE decrease greater than 0.05 and a BRISQUE increase greater than zero.

Each cm vector contains true positives, false positives, false negatives and true negatives, in that order. The positive event is poorer human ranking of the output with lower FADE. Begin with the scenes field within each city of primary or selected. Calculate the difference of the two rates within scenes with both groups, average within cities and then weight cities equally. Waterloo uses each scene as one block. In Waterloo, the denominators for the two unpaired macro rates differ. Use the matched means from verify.py for Table S12. Each rule has 24 informative Waterloo scenes. Use the diff_ci field in ivc_results.json for the original resampling order. The sensitivity script draws the difference first and is a separate check.

## Output gradients in Section 5.1

    python check_training.py

The two columns reference_mse (a) and teacher_mse (b) in training/steps.csv come from the 400 original training records for each of three seeds. The 40 entries reference_teacher_mse (c) in training/targets.csv are the fixed mean squared distances between each paired clear target and the corresponding cached teacher prediction. We exported c from the hash-checked stored pairs using the same preprocessing as the original calculation. The clear targets were decoded, area-resized to 256 by 256 and converted to RGB float32 in [0,1]. Differences from the stored teacher arrays were squared and averaged over pixels and channels in float64. Join by pair_id. The cosine is (a+b-c)/(2 sqrt(a b)). The first and last passes use steps 1–40 and 361–400. These are output-space statistics. Section 5.2 instead uses full parameter gradients, including LPIPS, from results/grad.jsonl. The scripts do not recreate the networks, predict images or train any model.

## Model environments

Windows x64, Python 3.12.10. Each of the two model locks has 46 exact versions and distribution hashes. The YAML files specify Python and pip and invoke the matching hashed pip list. Keep the YAML and lock together and run from this directory. Choose the desired environment.

    conda env create --file environment-cpu.yml
    conda env create --file environment-cu130.yml

The actual clean installation used uv 0.11.17 and the CPU lock in a virtual environment.

    uv venv --python 3.12.10 .clean
    uv pip sync --python .clean/Scripts/python.exe --require-hashes --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match win-py312.lock
    uv pip check --python .clean/Scripts/python.exe

Use .clean/Scripts/python.exe for the checks. The original GPU diagnostics used an RTX 5060 and torch 2.13.0+cu130, torchvision 0.28.0+cu130 and NumPy 2.4.4 with opencv-python-headless 4.12.0.88. The model locks use NumPy 2.2.6 within OpenCV's declared range. The installer, OS, Conda packages and driver are outside the pip hash set. Of these two model environments, only the CPU virtual environment was checked in a clean installation. The Conda builds, CUDA lock and a full rerun remain unverified.

## Optional re-analysis with the source databases

Obtain the databases under their providers' terms. Set EXBEDDE to the [exBeDDE](https://github.com/xiaofeng94/BeDDE-for-defogging) directory containing city directories and statistics/. Set IVC_DIR to the [Waterloo database](https://ivc.uwaterloo.ca/database/dehaze.html) directory containing allimages.mat, SubjectiveScores.xlsx and test images/. The original source is the Image and Vision Computing Laboratory at the University of Waterloo. See Waterloo-original-readme.txt for the full original notice. Cite K. Ma, W. Liu and Z. Wang, Perceptual evaluation of single image dehazing algorithms, ICIP 2015, [DOI](https://doi.org/10.1109/ICIP.2015.7351475), and the [exBeDDE paper](https://doi.org/10.1109/TIP.2020.2995264) as appropriate.

Use a fresh extraction. To reuse the image scores copy results/external.jsonl and results/ivc.jsonl to the same directory as the scripts, preserving file bytes. To recompute all scores instead, omit those two copies and run python score.py 4 external. The Waterloo script computes missing scores. Run in this order.

    python fixed_external_eval.py dev
    python fixed_external_eval.py hold
    python waterloo.py
    python sensitivity.py

The first operation writes the selection and source hashes that the second verifies. All scripts keep fresh results beside the scripts. Never publish generated local label files. Differences in the numerical library or file serialisation can affect byte-level comparisons. Inspect input hashes and numerical results separately.

## Optional image and checkpoint checks

Use [HazeFlow](https://github.com/cloor/HazeFlow) at commit 1135342bb53a8daf86619aae4d4148677197a649 with the compatibility patch described in the study repository. Set STUDY_DIR to the root containing study.py and study_multires.py and HAZEFLOW_CODE to the patched upstream root. Use the provider data, the custom NH20 split and the manifests described in the public study instructions. Set HAZEFLOW_DATASETS to a local input root with the following relative structure.

- HazeFlow_official/weights/hazeflow.pth with SHA-256 c9cbc3cf5bff8a2fbcfcb04cc4a2e26c0f412d34b3c9161b51ff7bf711e5ca68
- HazeFlow_multires_256_v1/train.json and test.json with valid local paths, and teacher_256/ containing manifest.json and the 40 numbered arrays
- HazeFlow_distill_NH20_ema_N3_128_seed17_v1/ with manifest.json and 03.npy for the single CPU optimisation step
- pretrained_model_cache/torch/hub/checkpoints/vgg16-397923af.pth

For parameter probes set MODEL_DIR to the directory containing models/ with the six original student subdirectories and model_final.pth for each. Run python grad.py on CUDA. For the grid check set NATIVE_OUTPUTS to the native root with paths in results/model_output_hashes.json and the score sidecar for baseline_n1/rtts/000.png. Run python score.py 4 grid followed by python summarize.py. The optional python clean_smoke.py also needs this native example, the CPU virtual environment and the listed CPU inputs.

Exact replay of these paths requires the corresponding original assets. The scripts check input and checkpoint identities. A new training run may produce other weights and should be analysed separately. The 815 processed images are withheld pending redistribution permission. A separate CPU replay verified the archived FFA-Net results in Table S5. Details follow below. No independent retraining or new observer experiment is claimed.


## Individual observer comparisons and known adjustments (Tables S16 to S20)

Use the archive root for all commands. The file summaries/ contains aggregate estimates, the fitted threshold tree, and scalar features of controlled variants. No individual observer records or source images are supplied. To check the saved table values without recomputing image scores or fitting anything, run:

    python check_added_tables.py

For a reconstruction of the individual comparisons from the original public data, set IVC_DIR to the Waterloo directory containing SubjectiveScores.xlsx and allimages.mat. Use the CPU environment specified above. The scripts check hashes and write local derived records in observer/. Use a fresh extraction for any new run. Compare against summaries/ ignoring local timestamps.

    python observer/panel.py
    python observer/comparisons.py

### Isolated environment for controlled adjustments

The two model locks intentionally remain unchanged. Use the following independent environment for the operations in supplementary Section 9. It includes scikit-learn 1.6.0, joblib 1.5.3, threadpoolctl 3.6.0, NumPy 2.4.4 and the opencv-python 5.1.0.95 distribution (runtime 5.1.0). Install only this OpenCV distribution in that environment. The lock was assembled after the experiment from the working environment. All 26 package versions are pinned and hashed. We verified dependency compatibility and imports with a new Windows x64 CPython 3.12.10 virtual environment. No experiments were repeated during this check. The optional Conda wrapper has not been tested.

    uv venv --python 3.12.10 .colour
    uv pip sync --python .colour/Scripts/python.exe --require-hashes --index-url https://pypi.org/simple adjustments/env/win-adjustments.lock
    uv pip check --python .colour/Scripts/python.exe
    .colour/Scripts/python.exe -B -c "import sys; sys.path.insert(0, 'adjustments'); import fit, measure, evaluate, brisque, pyfade"

For Conda, run conda env create --file environment-adjustments.yml from adjustments/env/ and return to the archive root. For the commands below use the isolated environment's Python. Rebuilding the lock is unnecessary. The associated requirements.in records all direct and transitive versions.

### Inspecting the saved estimates

In summaries/scene_effects.csv, first average the per-pair rate within a scene and arm (already stored as flag_lower or other_lower). Give each of the 24 comparable scenes equal weight in the final rate. Weighting by the number of pairs changes the estimand. Each strict-rule arm has a different composition from the original arm.

Table S19 panel A uses the three-class rows in summaries/performance.csv. Panel B uses method=binary there and in summaries/classes.csv. This secondary diagnostic uses 12 of 20 variants per scene. The two eligible classes are up and hue. The two-class model excludes the remaining variants in both fitting and testing. Its task has no reject class. The primary decision criteria apply only to the three-class task. Both sets of labels identify operations, without any observer assessment of these variants.

### Optional reconstruction

For the operation classification task, development and evaluation use 12 cities, 25 Waterloo scenes and 10 RTTS scenes. One unchanged image per scene supplied the baseline. To use the stored features in an isolated working copy, use the 26-package environment above. Copy only summaries/dev.jsonl into adjustments/, run the fit command below, then copy summaries/waterloo.jsonl and summaries/rtts.jsonl into adjustments/ and run the evaluation command. The reader can inspect summaries/rules.json without fitting. The two evaluation files must be absent until the fit is locked.

    python adjustments/fit.py
    python adjustments/evaluate.py

Optional reconstruction from images requires access to the exact assets in adjustments/bases.json. Use EXBEDDE, IVC_DIR and NATIVE_OUTPUTS as above with a fresh archive, without copying the stored jsonl files. Run the following sequence. Baseline scores are reused. The original variant run used Python 3.12.10, NumPy 2.4.4, OpenCV runtime 5.1.0, scikit-image 0.26.0, SciPy 1.17.1 and scikit-learn 1.6.0. It used the same FADE and BRISQUE implementations as the study. This is distinct from the OpenCV 4.12.0 and NumPy 2.2.6 CPU installation used for the observer analysis. Library changes may affect colour transforms or rounding. The raw-image reconstruction requires the exact archived images, including non-redistributed RTTS outputs.

    python adjustments/measure.py 2 dev
    python adjustments/fit.py
    python adjustments/measure.py 2 waterloo rtts
    python adjustments/evaluate.py

Do not transfer original opinion scores to the controlled adjustments. HazeFlow variants have no direct observer ratings. Sections 8 and 9 of the supplement give the analysis units, correction for multiple comparisons, decision criteria and limitations.

## FFA-Net outdoor baseline in Table S5

From the extracted archive root, run the following with Python 3.11 or later. The command reads the stored records and does no image processing.

    python ffa/check.py

The original summary is in [original.json](ffa/original.json). The [frozen inputs](ffa/frozen_inputs.json) identify the original evaluation script, checkpoint, model file, split lists, 40 source images and 20 output files by SHA-256. Original split files used machine-specific paths. The portable runner locates files by digest. [Per-image records](ffa/per_image.csv) and [replay results](ffa/comparison.json) preserve both scores and the comparison with the archive. For 10 NH20 validation, 5 NH20 test and 5 NH21 cases, the replay reproduced every PNG byte for byte. All 40 scores matched at stored precision. The six means in Table S5 are unchanged. The image-free command verifies stored digests and numbers. Only someone holding the files can verify their bytes directly.

### Optional replay with external assets

Use the [upstream FFA.py](https://github.com/zhilin007/FFA-Net/blob/6651bcf693edd3ba2d097f728676942bd40e6e99/net/models/FFA.py) at the commit in original.json. We recovered ots_train_ffa_3_19.pk from a [third-party mirror](https://huggingface.co/GOBUNU/NTIRE2025_RealWorld_Face_Restoration/blob/e3763fedf4f2693f6fc46480e2a31dff4e993274/model_zoo/team04_MiPortraitSR/ots_train_ffa_3_19.pk). Its SHA-256 matched the historical evaluation record.

    1c80e4ad4f4e8ae82ca773b66cbe47fd85ea78375e0a7f503b2585ed54da7723

Obtain these assets and the original paired NH-HAZE images under the providers' terms. Only the listed model file and weights are needed from their respective locations. No model, source images or rendered outputs are redistributed. Preserve source-file bytes and line endings.

    python ffa/replay.py --images NH_ROOT --weights OTS_FILE --model-source FFA_PY --output NEW_DIR --validate-only

Replace the four path arguments with local paths. To perform inference, omit --validate-only and select a new directory outside the archive. The script reports per-image differences in NEW_DIR/comparison.json. It uses 256 by 256 area resizing, RGB input, the original channel normalisation, three groups of 19 blocks and four CPU threads. PSNR and SSIM use clipped floating-point predictions before PNG quantisation. Recomputing from PNGs changes those inputs.

The archived replay ran on the existing Windows installation with Python 3.12.10, PyTorch 2.13.0+cu130 on CPU, NumPy 2.4.4, scikit-image 0.26.0 and opencv-python-headless 4.12.0.88. This records the historical environment. Its NumPy version exceeds the declared OpenCV range. The separate CPU dependency lock uses NumPy 2.2.6. The archived replay used the original evaluation code. The portable script carries over its inference and scoring logic with new path handling. Its input checks were verified without running inference. Numerical and PNG differences can arise on other installations. No full independent training run or new perceptual validation is implied.

## Image-level examples behind the interpretation of score changes

Run the following from the extracted archive root with the standard Python library.

    python check_examples.py

The script reads stored scalar results only. The saturation arrays in examples/saturation.json are the original whole-image summary for the ten RTTS scenes in order 000 through 009. Section 2.3 of the supplement uses the fixed one-step baseline and the Pure-GT student for seed 17 at 512 by 512. Table 1 uses means across seeds for its main counts. The separate adjustment example in Section 9.3 uses the Waterloo He09 image, the stored changes in summaries/waterloo.jsonl and the fixed cutoffs in summaries/rules.json. For the controlled RTTS variants use summaries/rtts.jsonl. These operations were applied to the original model outputs after native inference and resizing. No observer scored these variants.
