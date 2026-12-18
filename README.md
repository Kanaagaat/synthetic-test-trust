# When Synthetic Tests Pick the Wrong Glioma Detector

*Paired evidence on candidates trained on generated images, with two general-purpose image generators.*

> **CSCI1409 final project:** the course package (main comparison, saved predictions, metric recomputation,
> error analysis, one-cell demo) is in [`final/`](final/README.md).

Code, synthetic data and results of a paired study that started from the question: **can a test set made
by a general-purpose image generator replace a real test set for brain-MRI tumor detection?**

**Main result.** Used to choose one of 18 YOLO11n detectors, either synthetic test picked models that
missed 12–19 more of every 100 annotated glioma boxes (confidence 0.25) on held-out real images than the
model picked by the real test. The error was driven by the candidates trained only on synthetic gliomas;
without them the cost fell to 3–5 boxes and was uncertain (finding 5 below). With a second detector
architecture (RT-DETR-l) the synthetic tests again missed that the synthetic-only regime is much worse on
real images (finding 8).

> **All images under `generated/` are AI-generated** (OpenAI gpt-image; the second S-test: Google Gemini).
> They are not patient data and must not be used for any clinical purpose.

## The study in short

- **Data.** A fixed 1,350-image subset (train/val/test = 945/202/203) of the public Kaggle dataset
  [MRI for Brain Tumor with Bounding Boxes](https://www.kaggle.com/datasets/ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes)
  (listed on Kaggle under CC0; its images come from earlier public datasets, see [Licenses](#licenses)):
  glioma, meningioma, pituitary tumor and tumor-free 2D slices, split by leakage groups.
- **S-test.** For each of the 52 real glioma test images, one synthetic *twin* was generated from that
  image (same plane, tumor type, size and number of tumors; different anatomy and location). The S-test
  is the real test with every glioma image replaced by its twin; all other images are unchanged. Twin
  boxes were drawn blind. 51 twins were accepted.
- **Second S-test.** The same 52 references were given to a second general-purpose generator (Google
  Gemini, web app) with the same prompt and substitutions; all 52 Gemini twins were accepted and boxed
  blind. No model was trained on Gemini images, so this test checks whether a bias of the S-test is tied
  to the generator of the training images.
- **Models.** YOLO11n trained in six regimes (3 seeds each); with checkpoints after ~25/50/75 epochs and
  `best.pt`, 72 models are evaluated on both tests.

| Regime | Glioma training images | Real test AP50-95 | Real test AP50 | S-test AP50 |
|---|---|---:|---:|---:|
| A_full | 245 real | 0.621 | 0.864 | 0.976 |
| A_low | 61 real (25%) | 0.488 | 0.725 | 0.947 |
| B_low | 61 real + 182 copies | 0.457 | 0.672 | 0.940 |
| C_low | 61 real + 182 synthetic | 0.510 | 0.768 | 0.979 |
| C_full | 245 real + 245 synthetic | 0.621 | 0.834 | 0.967 |
| D | 245 synthetic, no real | **0.403** | **0.614** | **0.980** |

Glioma class, `best.pt`, mean of 3 seeds. AP50-95: full real test (203 images); AP50 columns: the 51
real/twin pairs (202 images).

**Findings.**
1. The S-test overstates almost every model (mean gap over 72 models: AP50 +0.25, recall +0.30), more
   for weaker models, and preserves their ranking poorly (Kendall τ = 0.23). This is not just a small
   test: on random halves of the test, two real halves agree with τ = 0.60, while an S-test half and the
   other real half agree with 0.21 (AP50, 72 models; lower in every one of 1,000 splits). Most of the gap
   comes from regime D; without it the difference shrinks to −0.13…−0.21 and, among the 15 best.pt models,
   cannot be told from real-test variability.
2. It changes the conclusions: it understates the loss from scarce real data (confidently in AP50 on the
   OpenAI S-test, not in recall or on the Gemini S-test), and it says synthetic
   gliomas fully replace the missing real ones, which the real test refutes.
3. Beyond this scale compression, it favors models trained on synthetic images: regime D, which never
   saw a real glioma, is the worst on the real test and on par with the best on the S-test
   (residual over never-synthetic models of equal real performance: AP50 +0.11, recall +0.22). The
   Gemini S-test gives a residual at least as large (AP50 +0.11, recall +0.31), so there is no evidence
   that the bias is tied to the generator of the training images.
4. Synthetic negatives (added 30 November 2026; analysis fixed before the images were generated): on 52
   OpenAI-generated tumor-free twins of the test gliomas, the three synthetic-only detectors (D) produced
   no glioma detection at confidence 0.25, so a generated look alone does not trigger them. Adding these
   images to the S-test raised the AP50-based selection cost from 19.5 to 21.9 missed boxes per 100
   (on this analysis' own 1,000 splits, hence 19.5 rather than the 19.2 of finding 5) instead of lowering it; replacing the 45 real tumor-free test images by their twins changed nothing.
   Never-synthetic models placed pituitary boxes on the normal gland in 10–16% of the generated
   tumor-free T1c slices, synthetic-trained ones in 0–3% (the dataset has no real tumor-free T1c images).
5. Cost of choosing a model by a synthetic test: picking one of the 18 trained detectors by either
   S-test, instead of the real test, selects a model that misses 12–19 more of every 100 glioma boxes on
   held-out real images (stratified split-half, 1,000 splits; worse in 95–100% of splits). Without the
   synthetic-only regime D among the candidates the cost falls to 3–5 and is uncertain. With one
   annotator for real and synthetic boxes (45 pairs), the cost of choosing by AP50 falls to 13 and 5,
   while the cost of choosing by recall stays at 15 and 17 (`viz/regret_annotator.json`). Counted per
   annotated box, not per patient (the dataset has no patient IDs).
6. As training data, synthetic gliomas give a small, uncertain gain with scarce real data, none with
   full data, and cannot replace real gliomas.
7. A logistic regression separates synthetic from real images with AUC 0.98; we found no sign that the
   synthetic images copy their references or the validation/test images.
8. Second architecture (added 3 December 2026; recipe, primary outcome and decision rule fixed before training):
   RT-DETR-l in four regimes (A_full, A_low, C_low, D; 3 seeds), trained on a local RTX 2060 SUPER. The
   pre-registered outcome replicates: D is worse than A_full on the real test (AP50 −0.237 [−0.371, −0.107])
   but level with it on the S-test (S-test − real difference of this contrast +0.236 [+0.106, +0.371]); the
   same holds for recall, on the Gemini S-test and with one annotator. Every RT-DETR regime scores near the
   S-test ceiling (AP50 0.96–0.99) and the S-test hardly ranks them (Kendall τ about 0 over 41
   checkpoints); D lies below the real range of the never-synthetic RT-DETR models, so its residual beyond
   scale compression cannot be estimated without extrapolation. For this architecture the ceiling alone may
   hide D's drop (`viz/rtdetr/summary.json`).
9. Repeated Gemini heads: 13 Gemini twins share one head (and two more pairs share one). Keeping one twin
   per head (38 pairs) leaves the conclusions about ranking, D and the selection cost unchanged, for every
   choice of the kept twin (`viz/gemini_template_check.json`, `viz/gemini_template_reps.json`).
10. Translation ablation: passing the twins through an unpaired CUT translator "synthetic → look of real"
    (trained on training images only, two configurations) kept every tumor but did not remove the
    fingerprint (classifier AUC 0.92–1.00) and did not change D's residual (`viz/ablation_cut*/`).

The scope is one training generator (two for the S-test), one prompt, one dataset and two detector
architectures (RT-DETR-l only in four regimes). A radiologist also read the real gliomas and both sets of
twins blind; the reading code is included (`scripts/radiologist_*.py`, `scripts/rq1_radiologist.py`, box
scenario `radiologist`), while the reader's boxes, ratings and every result computed from them will be added
with the reader's consent. Until then, the `radiologist` scenario of `regret_annotator.py`,
`tau_split_half.py --scenario radiologist`, `rq1_radiologist.py`, `rtdetr_radiologist.py` and
`gemini_template_check.py` cannot be run. A paper with the title above is in preparation.

## Repository layout

```
data/subset_v1/            real images and YOLO labels with the fixed split (split_manifest.csv: leakage groups)
weights/reference_detector.pt  YOLO11n trained on the real train split: box drafts, RQ3 embedding
prompts/                   generation prompts v1-v4 (v4 for all main batches; notes partly in Russian)
refs/pools.json            reference pools: train references for training images, test references only for twins
generated/
  manifest.csv             one row per generated image: reference, prompt version, revised prompt,
                           status, rejection reason, box review
  s_test/                  twins of the real test gliomas
                           labels_blind/ = evaluation boxes (drawn blind); labels/ = boxes reviewed from model drafts
  s_test_gemini/           Gemini twins of the same references (labels_blind/, prompts/ = exact prompt per twin,
                           spec.json, compare_sheet.jpg = reference | OpenAI twin | Gemini twin);
                           high_reasoning/ = 13 superseded images made with another reasoning level (not used)
  s_test_neg_gl/           tumor-free twins of the same 52 glioma references (synthetic negatives, no boxes);
                           review_p*.jpg = reference | glioma twin | tumor-free twin; pilot_v1/ = superseded pilot
  s_test_neg_free/         twins of the 45 real tumor-free test images (synthetic negatives, no boxes)
  train_low/, train_full/  synthetic training gliomas (labels/ = reviewed boxes, labels_draft/ = model drafts)
  real_test_blind/         blind re-annotation of the real test gliomas by the same annotator (one-annotator scenario)
  pilot*/                  prompt pilots (not used in the experiments)
colab/                     training notebook (Colab, T4) and its code;
                           runs_*/<run>/ = args.yaml, results.csv, done.json (YOLO11n weights: see Releases);
                           runs_pc/ = control rerun of A_full_s0 on the PC; runs_rtdetr/ = the 12 RT-DETR runs
                           (best.pt: release v1.1)
pc/                        scripts run on the local GPU: train_local.py (PC control and RT-DETR training),
                           eval_rtdetr_pc.py and rtdetr_check_pc.py (RT-DETR evaluation), cut_translate.py
scripts/                   all code
viz/                       results: rq1_many/summary.json, selfgen.json (and *_s_test_gemini.json for the
                           Gemini S-test), rq1_many/visible_control.json, regret.json (model-selection cost),
                           tau_split_half.json (real-vs-real baseline for rank agreement),
                           regret_annotator.json (selection cost under three box scenarios),
                           regret_score_average.json (selection by the mean of both S-tests),
                           neg_probe/analysis.json (synthetic negatives),
                           rtdetr/ (second architecture), pc_control.json, gemini_template_*.json
                           (without repeated Gemini heads), ablation_cut*/ (translation ablation),
                           rq3_classifier.json, leak_check.json, batch_table.csv, figures (viz/article/),
                           contact sheets
```

## Reproducing

Python 3.13; `pip install -r requirements.txt`. All scripts are run from the repository root.

1. **Reference pools:** `python scripts/make_pools.py`.
2. **Generation** needs the Codex CLI with its image-generation tool (an OpenAI account and usage limits):
   ```bash
   python scripts/generate_codex.py --prompt prompts/glioma_t1c_v4.md --pool S_test_refs --n 0 --per-ref 1 --seed 11 --out generated/s_test --purpose s_test --prefix syn_gl_st
   python scripts/generate_codex.py --prompt prompts/glioma_t1c_v4.md --pool R_train --n 0 --per-ref 1 --seed 31 --out generated/train_full --purpose train_full --prefix syn_gl_fu
   ```
   `train_low` used the same prompt with `--pool low_keep --per-ref 3 --prefix syn_gl_lo`. The generator
   is not deterministic, so new images will differ; the images used in the study are included.
   The Gemini twins were made by hand in the Gemini web app (a new chat per image):
   `python scripts/gemini_s_test.py spec` writes the exact prompt for each twin, `... ingest NAME FILE`
   converts a downloaded image and adds it to the manifest.
3. **Boxes:** drafts with `python scripts/prelabel.py --purpose <batch>`, review with
   `python scripts/review_server.py --purpose <batch>` (local web tool).
4. **Training:** `python scripts/build_train_sets.py`, `python scripts/pack_colab.py`, then
   `colab/train_rq2_colab.ipynb` on a Colab T4 (Ultralytics 8.4.190, 100 epochs, seeds 0–2).
5. **Weights:** download `runs_weights.zip` from the
   [release](../../releases) and unzip it in the repository root; it fills `colab/runs_*/<run>/weights/`.
   The RT-DETR-l weights are `rtdetr_weights.zip` in release v1.1 (`best.pt` of the 12 runs only; it fills
   `colab/runs_rtdetr/<run>/weights/`). Their absolute training paths were made relative and Ultralytics' git
   field dropped (`scripts/pack_rtdetr_weights.py`); the tensors are unchanged, `SHA256SUMS` in the zip lists
   both versions of each file.
6. **Evaluation:**
   ```bash
   python scripts/eval_many.py --runs colab/runs_A --runs colab/runs_BC --runs colab/runs_FD
   python scripts/rq1_selfgen.py
   python scripts/plot_article.py
   # second S-test (Gemini), control without the invisible real gliomas, model-selection cost, tau baseline
   python scripts/eval_many.py --runs colab/runs_A --runs colab/runs_BC --runs colab/runs_FD --syn s_test_gemini
   python scripts/rq1_selfgen.py --syn s_test_gemini
   python scripts/rq1_visible_control.py
   python scripts/regret.py
   python scripts/tau_split_half.py   # real-vs-real baseline for Kendall tau (cached stats only)
   python scripts/regret_annotator.py # selection cost under the box scenarios (cached stats only)
   python scripts/regret.py --average-scores   # selection by the mean of both S-test scores
   ```
   Synthetic negatives (generation needs the Codex CLI as in step 2; review by eye before any model is run):
   ```bash
   python scripts/generate_codex.py --prompt prompts/normal_t1c_v2.md --pool S_test_refs --negative --match-acq s_test --seed 41 --out generated/s_test_neg_gl --purpose s_test_neg_gl --prefix syn_neg_gl
   python scripts/generate_codex.py --prompt prompts/normal_twin_v1.md --pool S_test_free --negative --seed 42 --out generated/s_test_neg_free --purpose s_test_neg_free --prefix syn_neg_fr
   python scripts/neg_probe.py sheet && python scripts/neg_probe.py accept
   python scripts/neg_probe.py eval && python scripts/neg_probe.py analyze
   ```
7. **Synthetic data analysis:** `python scripts/rq3_classifier.py`, `python scripts/batch_table.py`,
   `python scripts/leak_check.py`.

8. **Without repeated Gemini heads** (cached stats, plus new evaluation runs on the reduced sets):
   `python scripts/gemini_template_check.py`, then `python scripts/gemini_template_reps.py`. The clusters of
   repeated heads are found with the tumor masked by the radiologist's boxes, so this step needs the reader's boxes.
9. **Second architecture and PC control** (local NVIDIA GPU; `pc/train_local.py` documents the recipe):
   ```bash
   python pc/train_local.py --zip rq2_data.zip                        # PC control: A_full seed 0 -> runs/A_full_s0_pc
   python pc/train_local.py --zip rq2_data.zip --arch rtdetr          # RT-DETR-l: A_full D A_low C_low x seeds 0-2
   python scripts/pc_control.py                                       # PC control vs the Colab seeds
   python scripts/rtdetr_check.py                                     # RT-DETR analysis (or pc/eval_rtdetr_pc.py
                                                                      # + pc/rtdetr_check_pc.py on the PC)
   ```
   From the released `best.pt` (release v1.1): `python scripts/eval_many.py --runs colab/runs_rtdetr --syn
   s_test_gemini --only-eval` fills the per-image stats cache (~7 min per checkpoint on a CPU), then
   `python scripts/rtdetr_primary_quick.py colab/runs_rtdetr s_test viz/rtdetr/primary_bestonly_s_test.json`
   (and the same with `s_test_gemini`) reproduces the pre-registered outcome and the regime contrasts. The
   ranking and residual parts of `rtdetr_check.py` use 41 checkpoints (epochs 25, 50, 75 and best), whose
   intermediate weights are not released.
   `rq2_data.zip` is made by `scripts/pack_colab.py`. RT-DETR is evaluated with Ultralytics' `RTDETR()`
   validator (`eval_tests.detector` picks it); loaded through `YOLO()` its numbers would be silently wrong.
10. **Translation ablation:** `python scripts/pack_cut_inputs.py`, `python pc/cut_translate.py --zip
    rq2_data.zip --inputs cut_inputs.zip [--official]` on the GPU, then `python scripts/ablation_cut.py
    [--official] ingest|sheet|content|check|eval|analyze`.

The control run `colab/runs_ctrl/A_full_s0_ctrl` repeats `A_full_s0` in a new Colab session; its training
curves and weights are identical to the original. The PC control run `colab/runs_pc/A_full_s0_pc` behaves
like another seed of A_full rather than a reproduction of the Colab run (`viz/pc_control.json`), so models
trained on the PC are compared only with each other.

## Licenses

- Code (`scripts/`, `colab/`, `pc/`): MIT, see `LICENSE`.
- Synthetic images, boxes, manifest and results: CC BY 4.0.
- Real images in `data/subset_v1/`: a subset of the Kaggle dataset
  [MRI for Brain Tumor with Bounding Boxes](https://www.kaggle.com/datasets/ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes)
  (Ahmed Sorour, 2024), listed there under CC0. Its description names two earlier public collections as its
  basis, and their terms (such as attribution under CC BY 4.0) may apply to the images as well, so please
  credit them too:
  - [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
    (Msoud Nickparvar, 2021, CC BY 4.0, doi:[10.34740/KAGGLE/DSV/2645886](https://doi.org/10.34740/KAGGLE/DSV/2645886)).
    It combines the figshare brain tumor dataset of Jun Cheng (T1c slices, CC BY 4.0,
    doi:[10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427); Cheng et al., PLOS ONE 10(10):
    e0140381, 2015, doi:[10.1371/journal.pone.0140381](https://doi.org/10.1371/journal.pone.0140381)), the SARTAJ
    collection below and [Br35H :: Brain Tumor Detection 2020](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection)
    (Ahmed Hamada, 2020; data files © their original authors), from which its tumor-free images come.
  - [Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)
    (Sartaj Bhuvaji et al., 2020, MIT, doi:[10.34740/KAGGLE/DSV/1183165](https://doi.org/10.34740/KAGGLE/DSV/1183165)).
- Model weights (`weights/`, release assets) are fine-tuned from Ultralytics YOLO11n and follow the
  Ultralytics license (AGPL-3.0); the RT-DETR-l weights (release v1.1) are fine-tuned from Ultralytics
  RT-DETR-l and follow the same license.

## Acknowledgments

Ultralytics YOLO11 for training and evaluation. The OpenAI image generator was called through the Codex
CLI; the Gemini twins were generated in the Gemini web app, operated by Claude in Chrome under the
author's supervision. Anthropic's Claude assisted with analysis code, documentation and figures; all boxes were drawn or
reviewed by the author.
