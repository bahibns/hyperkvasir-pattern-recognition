# HyperKvasir: 16-class classification and polyp segmentation

Pattern Recognition project, M2 I2A, UMBB. Author: Bahi. Defense: 17 Dec 2026.

## Protocol

* Fixed test set (1,513 images) + 5-fold cross-validation grouped by perceptual-hash clusters
(StratifiedGroupKFold, 16x16 phash, Hamming distance <= 32). See protocol/splits.csv
(md5 2b1237a61b826fef5cd696366b743cbd, see protocol/splits.md5).
* Decisions are taken on cross-validation only, never on the test set.
* Metrics: macro-F1 (main), balanced accuracy, MCC, per-class precision/recall/F1,
confusion matrices. CI95: 1000 bootstrap resamples over clusters.
* 16 classes (10,479 images) are classified; 7 rare classes (183 images) are handled separately.

## Main results (macro-F1)

* Best single model, ConvNeXt-T (EXP-006): CV 0.8806, test 0.8555.
* Ensemble of 9 models (ENS-9): CV 0.8870, test 0.8589.
* 7-class rare expert (R4, seed ensemble): CV 0.6922. Not demonstrably better than R1.
* Segmentation (U-Net, ConvNeXt-T encoder, 990 pairs): Dice 0.9128, IoU 0.8620 (CV).
* Differences between models are within confidence intervals, so they are not demonstrated.
* Combining the 16-class model and the rare expert (mixture of experts) gave no variant
that beats both baselines (negative result).

## Layout

* protocol/: splits, audit hashes, rare-class list
* src/: training scripts (src/from\_notebooks/ holds the scripts extracted from each notebook)
* notebooks/: one notebook per step, with its outputs
* results/oof/: out-of-fold and test probabilities of every model, metrics, registry
* results/exp009, moe, rare7, combine, analysis, segmentation/: outputs of the matching notebooks
* results/tables/, results/figures/: all tables and figures
* logs/: training and commit logs
* docs/: detailed report and slide plan (to be added)

## Data

HyperKvasir (Borgli et al., 2020). Images are not redistributed here: download them
from the official source.

## Environment

Run on Kaggle (T4 x2): Python 3.13, torch 2.11.0, timm 1.0.30.


Note: src/from_notebooks/ keeps the training script as run in each notebook. train_exp.py differs between notebooks 03, 04 and 05 (three versions). No script was extracted for EXP-001 (notebook 02).
- results/figures_summary/: 14 summary figures (fig01-fig14) built from the final numbers, used in the slides

- `results/baseline_classique/`: classical-descriptor baseline (HOG+LBP+HSV+Hu, SVM-RBF and LogReg), notebook 17.
