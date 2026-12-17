# HyperKvasir: 16-class classification and polyp segmentation

Pattern Recognition project (RFVI), M2 I2A, UMBB. Authors: Hammache Abdelmalek, Bensoula Abdelbahi, Ferguene Sid Ahmed. Defense: 17 Dec 2026.

## Protocol

- Fixed test set (1,513 images) + 5-fold cross-validation grouped by perceptual-hash clusters (StratifiedGroupKFold, 16x16 phash, Hamming distance <= 32). See `protocol/splits.csv` (md5 `2b1237a61b826fef5cd696366b743cbd`, see `protocol/splits.md5`).
- Decisions are taken on cross-validation only, never on the test set.
- Metrics: macro-F1 (main), balanced accuracy, MCC, per-class precision/recall/F1, confusion matrices. CI95: 1000 bootstrap resamples over clusters.
- 16 classes (10,479 images) are classified; 7 rare classes (183 images) are handled separately.

## Main results (macro-F1)

| Model | CV | Test |
|---|---|---|
| Classical baseline, HOG+LBP+HSV+Hu + SVM-RBF (BASE-SVM) | 0.6994 | 0.6889 |
| Classical baseline, same descriptors + LogReg (BASE-LR) | 0.6907 | 0.6931 |
| ConvNeXt-T reference (EXP-001) | 0.8709 | 0.8523 |
| Best single model, ConvNeXt-T (EXP-006) | 0.8806 | 0.8555 |
| Ensemble of 9 models (ENS-9) | 0.8870 | 0.8589 |

- Fine-tuned ConvNeXt-T beats the classical baseline by about 0.17 macro-F1 (CV and test). The baseline is untuned and computed at 128 px, so it is a reference point, not a bound.
- Differences between ConvNeXt recipes are within confidence intervals, so they are not demonstrated.
- 7-class rare expert (R4, seed ensemble): CV 0.6922. Not demonstrably better than R1.
- Combining the 16-class model and the rare expert (mixture of experts) gave no variant that beats both baselines (negative result).
- Segmentation (U-Net, ConvNeXt-T encoder, 990 pairs): Dice 0.9128, IoU 0.8620 (CV).

## Quick demo (no GPU, no images)

    pip install numpy pandas matplotlib
    python demo/demo.py            # EXP-006 by default
    python demo/demo.py EXP-006 7  # 2nd argument: random seed for the 5 sample images

Recomputes the macro-F1 of EXP-006 (CV 0.8806, test 0.8555) from the stored predictions, prints 5 test predictions with temperature-calibrated probabilities and writes a confusion matrix. It replays stored predictions; it does not run the network (no weights are stored).

## Layout

- `protocol/`: splits, audit hashes, rare-class list
- `src/`: training scripts (`src/from_notebooks/` holds the scripts extracted from each notebook)
- `notebooks/`: one notebook per step, with its outputs (17 = classical baseline)
- `demo/`: reproducibility demo
- `results/oof/`: out-of-fold and test probabilities of every model, metrics, registry
- `results/baseline_classique/`: classical-descriptor baseline (scores, per-class tables, confusion matrices, figures)
- `results/exp009`, `moe`, `rare7`, `combine`, `analysis`, `segmentation/`: outputs of the matching notebooks
- `results/tables/`, `results/figures/`: all tables and figures
- `results/figures_summary/`: 14 summary figures (fig01-fig14) built from the final numbers, used in the slides
- `logs/`: training and commit logs
- `docs/`: reserved for the report and slides (not added yet)

## Data and licence

HyperKvasir (Borgli et al., Scientific Data, 2020, doi:10.1038/s41597-020-00622-y), open access under CC BY 4.0. Dataset: https://datasets.simula.no/hyper-kvasir/ (OSF doi:10.17605/OSF.IO/MH9SJ). Images are not redistributed here: download them from the official source.

## Environment

Run on Kaggle (T4 GPU): Python 3.13, torch 2.11.0, timm 1.0.30. The classical baseline runs on CPU (scikit-image, scikit-learn).

Note: `src/from_notebooks/` keeps the training script as run in each notebook. `train_exp.py` differs between notebooks 03, 04 and 05 (three versions). No script was extracted for EXP-001 (notebook 02). All versions use the same `protocol/splits.csv`.

- `docs/`: final report (PDF) and defense slides (PPTX).

- `results/confusion_matrices/`: confusion matrices (CV and test) of all 16-class experiments and ensembles, notebook 18.

- `results/confusion_matrices/`: confusion matrices (CV and test) of all 16-class experiments and ensembles, notebook 18.
