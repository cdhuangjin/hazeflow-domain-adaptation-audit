# R1 comparison outputs and reproduction materials

This archive accompanies manuscript 267386528, *An Empirical Study of Domain Adaptation and Enhancement Risk in ODE-Based Real-World Dehazing*, by Jin Huang and Qiao Li. The numerical results are frozen observations from the authors' local runs. Reproducing the study from a different environment requires obtaining the datasets, checkpoint and dependencies below. The complete third-party rerun remains open.

## Figure and table sources

| Manuscript material | Data supplied | Script |
|---|---|---|
| NH-HAZE 2020 examples and 128-pixel RTTS examples and upper-half crops | `legacy_figure_inputs.json` and `model_output_hashes.json` | `render_frozen_figures.py` |
| Teacher coefficient PSNR curve | `teacher_weight_and_context.json`, `reproduce/figure2_values.json`, vector PDF | `regenerate_figure2.py` |
| Whole-image saturation plot | `saturation_and_dcp.json`, vector PDF | `render_frozen_figures.py` |
| Enhancement-risk examples at 512 pixels square | `risk_case_scores.json` with RGB panel and crop identities and measured FADE, BRISQUE and whole-image saturation | `plot_risk_cases.py` |
| Pilot, 256/512 and contextual baseline tables | `frozen_metrics.json`, `multi256_summary.json`, `saturation_and_dcp.json`, `ffa_ots.json`, `clahe_pilot.json`, `tables/tables_end.tex` | `study.py`, `study_multires.py`, `eval_context.py`, `clahe_eval.py` |
| Teacher coefficient tables | `teacher_weight_and_context.json`, `tables/tables_end.tex` | `study_weight_ablation.py` |
| R1 LPIPS tables | `lpips_ablation_summary.json`, `tables/new_tables.tex` | `study_lpips.py`, `summarize_lpips.py`, `render_results.py` |
| R1 native-resolution and teacher count tables | `rtts_native_summary.json`, `teacher_n5_summary.json`, `tables/new_tables.tex` | `r1_inference.py`, `verify_bc.py`, `render_results.py` |

JSON filenames without a directory in the table are under `results/`. `manifest.json` gives SHA-256 and size for every other member. `results/model_output_hashes.json` gives the expected image file hashes and image sizes for each experimental group, including derived photographs retained locally by the authors. The archived RTTS per-image scores are in `pilot_rtts_per_image.json` and `rtts512_per_image.json`. SHA-256 equality checks the frozen files. Regenerated images can differ when CPU, GPU, decoder or software versions change.

## Source access and rights

- Get the HazeFlow upstream code at commit `1135342bb53a8daf86619aae4d4148677197a649`. Apply the included compatibility patch and use the official checkpoint identified in the public study README. [Upstream HazeFlow](https://github.com/cloor/HazeFlow)
- Use the fixed NH-HAZE 2020 and NH-HAZE 2021 image IDs and compare the input hashes against `results/input_hashes.json`. The NH-HAZE 2020 authors provide use and publication permission for images on their site with attribution. The exact study copies came from the PHATNet-author redistribution. [NH-HAZE 2020 source and attribution](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/) · [PHATNet data links](https://github.com/pp00704831/PHATNet)
- Use RTTS images from the specified `fuhao7i/RTTS` snapshot `6f5aaf4031975a6016157f144e5b373a8ba6f392`. The RESIDE paper describes a collection of RTTS photos from several sources. The study has not verified public redistribution rights for the selected RTTS photos or their dehazed derivatives. [RESIDE paper](https://arxiv.org/abs/1712.04143)
- This public archive supplies measured data, a hash inventory, code and numerical figures. To reconstruct the photographic panels, obtain the data lawfully, regenerate the model outputs locally and follow the commands below. The project MIT license covers study code. Model weights and third-party imagery are subject to their respective terms.

## Reproduction

The examples below are for POSIX shells. Use a compatible PyTorch and torchvision build. Install `reproduce/requirements-study.txt` and Matplotlib. Figure regeneration was checked with Matplotlib 3.10.9 and Pillow 12.2.0. Set `HF`, `WEIGHTS`, `NH20`, `NH21`, `RTTS`, `BRISQUE_DIR` and `WORK` as described in the [public study README](https://github.com/cdhuangjin/hazeflow-domain-adaptation-audit). Set `MULTI` to the local three-seed output root containing `eval/`, `models/` and `summary.json`. Prepare and verify `train.json`, `val.json`, `test.json`, `nh21.json` and `rtts.json` first.

### Quantitative plots and pilot montages

```bash
python reproduce/render_frozen_figures.py --results results --output "$WORK/figures"
python reproduce/regenerate_figure2.py
```

The teacher coefficient plotting script writes `weight_ablation_psnr.pdf` alongside the script.

To recreate the pilot montages, use the public study's 128-pixel recipes and the first five Pure-GT outputs for CLAHE. Organize the locally generated output files with the names in `results/legacy_figure_inputs.json`. The names `A_N1`, `B_N3`, `DistillLPIPS_N1` and `PureGT_N1` designate Original N=1, Original N=3, Distilled N=1 and Pure-GT N=1. The CLAHE PNGs use `PureGT_CLAHE`. If author-local access is authorized, the `outputs/pilot_128` tree in the separate local companion archive already uses those names.

```bash
python reproduce/render_frozen_figures.py --results results --output "$WORK/figures" \
  --legacy-dir "$WORK/legacy" --nh20 "$NH20" --rtts "$RTTS"
```

Use `--allow-output-hash-drift` with independently regenerated model outputs only when you have recorded the hash differences. The renderer still checks the RTTS and NH-HAZE input hashes.

### Enhancement-risk comparison

Use the three-seed recipes in the public study README. In the multiresolution evaluation folder create `rtts512_baseline_n1`, `rtts512_baseline_n3`, `rtts512_distill_s17` and `rtts512_pure_s17` containing the paired `NNN.png` and `NNN.json` files. The script recomputes FADE and BRISQUE on the PNGs and checks the accompanying evaluation JSON. Input and output image saturation use OpenCV float HSV. The rows for cases 003 and 008 record the matching crop coordinates.

```bash
python reproduce/plot_risk_cases.py --rtts-manifest "$WORK/rtts.json" \
  --eval-root "$MULTI/eval" --brisque-model-dir "$BRISQUE_DIR" \
  --scores-out "$WORK/risk_case_scores.json" --figure-out "$WORK/figures/risk_cases.pdf"
```

### Additional experiments

For the teacher coefficient sweep use the multiresolution 256 training recipe with `study_weight_ablation.py` and `--teacher-weight 0.1` or `--teacher-weight 1.0`. The released multiresolution recipe already provides the weight-zero and weight-0.5 runs. Use the same cached teacher and match the seed and sample order.

For the R1 LPIPS sweep, run `study_lpips.py train` for each of weights 0.0 and 0.5 and seeds 17, 42 and 2026. Set `--recipe pure --size 256 --lpips-weight WEIGHT --seed SEED`. Evaluate paired inputs with `--size 256` and RTTS with `--size 512 --no-reference --brisque-model-dir "$BRISQUE_DIR"`. The aggregator reuses the historical weight-0.1 Pure-GT outputs. Arrange the new run directories as `w0.0_s17`, `w0.0_s42`, `w0.0_s2026`, `w0.5_s17`, `w0.5_s42` and `w0.5_s2026`, each with its `eval/{val,test,nh21,rtts}` subdirectories.

```bash
python reproduce/summarize_lpips.py --history "$MULTI" --runs "$WORK/lpips/runs" \
  --output "$WORK/lpips_ablation_summary.json"
```

For native RTTS and the five-step teacher set `HAZEFLOW_R1_EXPERIMENTS` to the result directory, `HAZEFLOW_STUDY_MODULE_DIR` to the extracted `reproduce/` directory, `HAZEFLOW_MULTI` to the regenerated multiresolution checkpoints and eval tree, `HAZEFLOW_MANIFEST_DIR` to the paired-manifest directory, and `HAZEFLOW_RTTS_MANIFEST`, `HAZEFLOW_CODE`, `HAZEFLOW_WEIGHTS`, and `HAZEFLOW_PILOT` to the corresponding local inputs. The pilot input directory holds the 128-pixel result PNGs and matching score JSONs. See `reproduce/BC_PROTOCOL.md` for timing and memory measurement.

```bash
python reproduce/r1_inference.py teacher_n5
python reproduce/r1_inference.py native
python reproduce/verify_bc.py
```

Render the R1 LaTeX table fragment using `python reproduce/render_results.py --results-dir results --output "$WORK/new_tables.tex"`. This uses the frozen numerical data above. For the contextual DCP and FFA-Net baselines, run `reproduce/eval_context.py dcp` or `reproduce/eval_context.py ffa` with `--manifests "$WORK" --output PATH`. The FFA-Net run additionally requires `--ffa-source` for `net/models/FFA.py` from upstream commit `6651bcf693edd3ba2d097f728676942bd40e6e99` and `--ffa-weights` for the official OTS checkpoint. [Upstream FFA-Net](https://github.com/zhilin007/FFA-Net)
