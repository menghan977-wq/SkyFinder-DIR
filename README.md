# SkyFinder temperature regression
Menghan Hu · Research Take-home Assessment · December 2026

[Read the experimental report (PDF)](deliverables/SkyFinder_take_home_report.pdf)

This project adapts Deep Imbalanced Regression to air-temperature prediction from outdoor webcam images. Inverse-square-root frequency weighting reduced overall test MAE from 4.733°C to 4.196°C. Adding label and feature smoothing improved few-shot MAE from 6.807°C to 6.538°C, while overall MAE rose to 4.451°C. All comparisons use the same split and one training seed.

## Verify the report from predictions
From a clean checkout, run `python3 check_results.py` from the repository root. This uses the Python standard library, the frozen test split and five sets of saved predictions. It checks image identity, targets, shot labels, sample counts, MAE and MSE against all 25 rows in `results/table2_full.csv`. This check requires neither images nor trained weights.

## Reproduce the training protocol
Obtain the [SkyFinder images](https://cs.valdosta.edu/~rpmihail/skyfinder/) and place them under `data/` using the exact relative paths in `skyfinder-dir/data/skyfinder.csv`. The index contains all 81,046 samples and the fixed split. For example, the first entry resolves to `data/skyfinder/10066/10066/20130101_091628.jpg`.

On a CUDA host, install a compatible PyTorch and torchvision pair (with torch.load support for weights_only), then run these commands from the repository root using the same Python environment:

    python -m pip install -r skyfinder-dir/requirements-core5.txt
    bash run_reported_models.sh

The shell script runs the five models sequentially from random initialization. Validation MAE selects the checkpoint for testing. The current trainer writes predictions and checkpoints, including per-epoch snapshots, under `reruns/`. Allow storage for those snapshots. The launcher explicitly uses the Gaussian width 9 and sigma 1 recorded by the runs. The original GPU software versions were not pinned. This archive supplies the local implementation and recorded arguments. Raw images and checkpoint weights are separate from the attachment.

## Evidence
Each method directory under `results/` contains saved test predictions, original run arguments in `test_metrics.json`, a training log and a per-epoch history. Four weighted models have records for epochs 1–90. Vanilla's standalone log ends at zero-based epoch 44. Its included history was recovered from the saved checkpoint and covers epochs 1–89. The evaluation log records loading the epoch-89 checkpoint. The training budget was 90 epochs. Completion of Vanilla epoch 90 is unverified.

The split CSVs and metadata-only baseline metrics are in `skyfinder-dir/data/`. Figure 1 uses the train_count column of temperature_bin_split_counts.csv. Figure 2 shows the percentage change from SQINV to SQINV+LDS+FDS in overall MAE, few-shot MAE and few-shot MSE. The controlled temperature-gap study is proposed follow-up work.

Method reference: Yang et al., [Delving into Deep Imbalanced Regression](https://dir.csail.mit.edu/), ICML 2021.
