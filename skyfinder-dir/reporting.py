"""Report-ready result tables and figures derived from saved predictions."""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import gmean


SHOT_ORDER = ["many", "medium", "few", "zero"]


def _error_metrics(frame):
    absolute = frame["absolute_error_c"].to_numpy(dtype=np.float64)
    squared = frame["squared_error_c2"].to_numpy(dtype=np.float64)
    signed = frame["error_c"].to_numpy(dtype=np.float64)
    return {
        "sample_count": int(len(frame)),
        "mae": float(np.mean(absolute)),
        "mse": float(np.mean(squared)),
        "rmse": float(np.sqrt(np.mean(squared))),
        "gmean": float(gmean(absolute)),
        "bias": float(np.mean(signed)),
        "median_absolute_error": float(np.median(absolute)),
    }


def generate_result_artifacts(run_dir):
    """Generate tables and plots without changing any model computation."""
    predictions_path = os.path.join(run_dir, "test_predictions.csv")
    if not os.path.exists(predictions_path):
        return []

    predictions = pd.read_csv(predictions_path, dtype={"CamId": str})
    generated = []

    group_rows = []
    group_rows.append({"scope": "overall", **_error_metrics(predictions)})
    for scope in SHOT_ORDER:
        part = predictions[predictions["shot_category"] == scope]
        if len(part):
            group_rows.append({"scope": scope, **_error_metrics(part)})
    group_metrics = pd.DataFrame(group_rows)
    path = os.path.join(run_dir, "test_group_metrics.csv")
    group_metrics.to_csv(path, index=False)
    generated.append(path)

    bin_rows = []
    for bin_id, part in predictions.groupby("bin_id", sort=True):
        bin_rows.append({
            "bin_id": int(bin_id),
            "temperature_bin_lower_c": int(bin_id) - 28,
            "temperature_bin_upper_c": int(bin_id) - 27,
            "train_sample_count": int(part["train_bin_count"].iloc[0]),
            "shot_category": part["shot_category"].iloc[0],
            "mean_target_temperature_c": float(part["target_temperature_c"].mean()),
            "mean_predicted_temperature_c": float(part["predicted_temperature_c"].mean()),
            **_error_metrics(part),
        })
    bin_metrics = pd.DataFrame(bin_rows)
    path = os.path.join(run_dir, "test_bin_metrics.csv")
    bin_metrics.to_csv(path, index=False)
    generated.append(path)

    camera_rows = []
    for camera, part in predictions.groupby("CamId", sort=True):
        camera_rows.append({"CamId": camera, **_error_metrics(part)})
    camera_metrics = pd.DataFrame(camera_rows).sort_values(
        ["mae", "CamId"], ascending=[False, True]
    )
    path = os.path.join(run_dir, "test_camera_metrics.csv")
    camera_metrics.to_csv(path, index=False)
    generated.append(path)

    top_errors = predictions.sort_values(
        "absolute_error_c", ascending=False
    ).head(50)
    path = os.path.join(run_dir, "test_top_errors.csv")
    top_errors.to_csv(path, index=False)
    generated.append(path)

    generated.extend(
        _generate_plots(run_dir, predictions, group_metrics, bin_metrics)
    )

    manifest_path = os.path.join(run_dir, "results_manifest.json")
    manifest = {
        "epoch_checkpoints": {
            "policy": "retain every completed epoch; keep all snapshots when archiving the run",
            "files": ["epochs/" + name for name in sorted(os.listdir(os.path.join(run_dir, "epochs")))
                      if name.startswith("epoch_") and name.endswith(".pth.tar")]
                     if os.path.isdir(os.path.join(run_dir, "epochs")) else [],
        },
        "core_outputs": {
            "training.log": "Complete console training log and arguments",
            "training_history.csv": "Per-epoch training and validation metrics",
            "ckpt.pth.tar": "Last model checkpoint",
            "ckpt.best.pth.tar": "Best validation checkpoint used for testing",
            "test_metrics.json": "Test metrics and complete run arguments",
            "test_predictions.csv": "One prediction and error record per test image",
        },
        "tables": {
            "test_group_metrics.csv": "Paper-style overall and shot metrics",
            "test_bin_metrics.csv": "Per-temperature-bin metrics",
            "test_camera_metrics.csv": "Per-camera metrics",
            "test_top_errors.csv": "Fifty largest absolute test errors",
        },
        "figures": {
            "training_curves.png": "Training loss and validation MAE by epoch",
            "prediction_scatter.png": "Predicted versus target temperature",
            "mae_by_temperature_bin.png": "MAE and train density by temperature bin",
            "shot_metrics.png": "MAE and GM by shot region",
        },
    }
    with open(manifest_path, "w") as handle:
        json.dump(manifest, handle, indent=2)
    generated.append(manifest_path)
    return generated


def _generate_plots(run_dir, predictions, group_metrics, bin_metrics):
    try:
        os.environ.setdefault(
            "MPLCONFIGDIR",
            os.path.join(tempfile.gettempdir(), "skyfinder-matplotlib-cache"),
        )
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    generated = []
    colors = {
        "many": "#4C78A8",
        "medium": "#F2CF5B",
        "few": "#E45756",
        "zero": "#9467BD",
    }

    history_path = os.path.join(run_dir, "training_history.csv")
    if os.path.exists(history_path):
        history = pd.read_csv(history_path)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(history["epoch"], history["train_loss"], color="#4C78A8")
        axes[0].set(title="Training loss", xlabel="Epoch", ylabel="L1 loss")
        axes[1].plot(
            history["epoch"], history["val_overall_mae"],
            label="Overall", color="black", linewidth=2,
        )
        for scope in SHOT_ORDER:
            column = f"val_{scope}_mae"
            if column in history and history[column].notna().any():
                axes[1].plot(
                    history["epoch"], history[column],
                    label=scope.title(), color=colors[scope],
                )
        axes[1].set(title="Validation MAE", xlabel="Epoch", ylabel="MAE (°C)")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        path = os.path.join(run_dir, "training_curves.png")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        generated.append(path)

    fig, ax = plt.subplots(figsize=(6, 6))
    for scope in SHOT_ORDER:
        part = predictions[predictions["shot_category"] == scope]
        if len(part):
            ax.scatter(
                part["target_temperature_c"],
                part["predicted_temperature_c"],
                s=10, alpha=0.45, label=scope.title(), color=colors[scope],
            )
    lower = min(
        predictions["target_temperature_c"].min(),
        predictions["predicted_temperature_c"].min(),
    )
    upper = max(
        predictions["target_temperature_c"].max(),
        predictions["predicted_temperature_c"].max(),
    )
    ax.plot([lower, upper], [lower, upper], "--", color="black", linewidth=1)
    ax.set(
        title="Temperature predictions",
        xlabel="Target temperature (°C)",
        ylabel="Predicted temperature (°C)",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    path = os.path.join(run_dir, "prediction_scatter.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(path)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    centers = bin_metrics["temperature_bin_lower_c"] + 0.5
    ax.plot(centers, bin_metrics["mae"], marker="o", markersize=3, color="#E45756")
    ax.set(xlabel="Temperature bin (°C)", ylabel="Test MAE (°C)", title="Error by temperature bin")
    density_axis = ax.twinx()
    density_axis.bar(
        centers, bin_metrics["train_sample_count"], width=0.8,
        alpha=0.18, color="#4C78A8",
    )
    density_axis.set_ylabel("Training samples")
    fig.tight_layout()
    path = os.path.join(run_dir, "mae_by_temperature_bin.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(path)

    shot = group_metrics[group_metrics["scope"].isin(SHOT_ORDER)].copy()
    shot["scope"] = pd.Categorical(shot["scope"], SHOT_ORDER, ordered=True)
    shot = shot.sort_values("scope")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    bar_colors = [colors[str(scope)] for scope in shot["scope"]]
    axes[0].bar(shot["scope"].astype(str), shot["mae"], color=bar_colors)
    axes[0].set(title="MAE by shot region", ylabel="MAE (°C)")
    axes[1].bar(shot["scope"].astype(str), shot["gmean"], color=bar_colors)
    axes[1].set(title="GM by shot region", ylabel="GM (°C)")
    fig.tight_layout()
    path = os.path.join(run_dir, "shot_metrics.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(path)
    return generated
