#!/usr/bin/env python3
"""Generate supervisor-ready Objective B scheduled-sampling figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "figures"
LOG_ROOT = REPO_ROOT / "outputs" / "logs" / "fyp2" / "obj_b"

RUNS = {
    "Ramp to 1.0": LOG_ROOT / "result_ss_1.0" / "objB_results.json",
    "Fixed 0.4737": LOG_ROOT / "result_ss_bestprob" / "objB_results.json",
}

COLORS = {
    "Ramp to 1.0": "#2563eb",
    "Fixed 0.4737": "#7c3aed",
}


def load_runs() -> dict[str, list[dict]]:
    runs = {}
    for name, path in RUNS.items():
        with path.open("r", encoding="utf-8") as handle:
            runs[name] = json.load(handle)
    return runs


def finish_figure(fig: plt.Figure, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)


def add_legacy_notice(fig: plt.Figure) -> None:
    fig.text(
        0.5,
        0.01,
        "Historical metric only — old CER normalization and constrained decoding; do not compare with corrected CER",
        ha="center",
        fontsize=9,
        color="#b91c1c",
        weight="bold",
    )


def plot_legacy_cer(runs: dict[str, list[dict]]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for name, rows in runs.items():
        epochs = [row["epoch"] for row in rows]
        cer = [row["val_cer"] for row in rows]
        ax.plot(epochs, cer, label=name, color=COLORS[name], linewidth=2)
        best_index = int(np.argmin(cer))
        ax.scatter(epochs[best_index], cer[best_index], color=COLORS[name], s=55, zorder=3)
        ax.annotate(
            f"{cer[best_index]:.4f} @ ep{epochs[best_index]}",
            (epochs[best_index], cer[best_index]),
            xytext=(7, -16),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_title("Objective B Historical Validation CER Trends")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Historical validation CER")
    ax.grid(alpha=0.25)
    ax.legend()
    add_legacy_notice(fig)
    fig.subplots_adjust(bottom=0.13)
    finish_figure(fig, "01_legacy_cer_curves.png")


def plot_legacy_schedules(runs: dict[str, list[dict]]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for name, rows in runs.items():
        ax.plot(
            [row["epoch"] for row in rows],
            [row["sampling_prob"] for row in rows],
            label=name,
            color=COLORS[name],
            linewidth=2,
        )
    ax.set_title("Scheduled-Sampling Probability Used in Historical Runs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Probability of using model prediction")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    add_legacy_notice(fig)
    fig.subplots_adjust(bottom=0.13)
    finish_figure(fig, "02_legacy_sampling_probability.png")


def plot_legacy_best_summary(runs: dict[str, list[dict]]) -> None:
    names = list(runs)
    best_rows = [min(runs[name], key=lambda row: row["val_cer"]) for name in names]
    values = [row["val_cer"] for row in best_rows]
    fig, ax = plt.subplots(figsize=(9, 5.8))
    bars = ax.bar(names, values, color=[COLORS[name] for name in names], width=0.62)
    for bar, row in zip(bars, best_rows):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"CER {row['val_cer']:.4f}\nepoch {row['epoch']}\np={row['sampling_prob']:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Historical Best CER by Scheduled-Sampling Strategy")
    ax.set_ylabel("Historical best validation CER")
    ax.set_ylim(min(values) - 0.01, max(values) + 0.025)
    ax.grid(axis="y", alpha=0.25)
    add_legacy_notice(fig)
    fig.subplots_adjust(bottom=0.13)
    finish_figure(fig, "03_legacy_best_cer_summary.png")


def sampling_probability(epoch_index: int, start: int, end: int, maximum: float) -> float:
    if epoch_index < start:
        return 0.0
    if epoch_index >= end:
        return maximum
    return ((epoch_index - start) / (end - start)) * maximum


def plot_schedule_design() -> None:
    displayed_epochs = np.arange(1, 41)
    epoch_indices = displayed_epochs - 1
    full = [sampling_probability(int(index), 1, 20, 1.0) for index in epoch_indices]
    capped = [sampling_probability(int(index), 5, 15, 0.47368421052631576) for index in epoch_indices]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.plot(displayed_epochs, full, label="Full ramp: 0 → 1.0", color="#2563eb", linewidth=2.5)
    ax.plot(displayed_epochs, capped, label="Capped ramp: 0 → 0.4737", color="#16a34a", linewidth=2.5)
    ax.axhline(0.47368421052631576, color="#16a34a", linestyle="--", alpha=0.45)
    ax.set_title("Objective B Experimental Schedule Design")
    ax.set_xlabel("Displayed training epoch")
    ax.set_ylabel("Probability of using model prediction")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.text(
        0.5,
        0.01,
        "The capped experiment retains approximately 53% ground-truth guidance after its ramp.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.13)
    finish_figure(fig, "04_schedule_design_comparison.png")


def plot_preliminary_diagnostics() -> None:
    standard_cer = 2.7684
    constrained_cer = 2.2374
    standard_eos = 0.0
    constrained_eos = 33.1
    reference_length = 16.51
    standard_length = 50.0
    constrained_length = 43.8
    substitutions = 4830
    deletions = 4
    insertions = 13266

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].bar(["Standard", "Constrained"], [standard_cer, constrained_cer], color=["#dc2626", "#f59e0b"])
    axes[0, 0].set_title("Corrected CER")
    axes[0, 0].set_ylabel("CER")
    for index, value in enumerate([standard_cer, constrained_cer]):
        axes[0, 0].text(index, value + 0.05, f"{value:.4f}", ha="center")

    axes[0, 1].bar(["Standard", "Constrained"], [standard_eos, constrained_eos], color=["#dc2626", "#f59e0b"])
    axes[0, 1].set_title("EOS Reached Rate")
    axes[0, 1].set_ylabel("Percent")
    axes[0, 1].set_ylim(0, 100)
    for index, value in enumerate([standard_eos, constrained_eos]):
        axes[0, 1].text(index, value + 2, f"{value:.1f}%", ha="center")

    axes[1, 0].bar(
        ["Reference", "Standard pred.", "Constrained pred."],
        [reference_length, standard_length, constrained_length],
        color=["#64748b", "#dc2626", "#f59e0b"],
    )
    axes[1, 0].set_title("Average Character Length")
    axes[1, 0].tick_params(axis="x", rotation=12)

    axes[1, 1].bar(["Substitution", "Deletion", "Insertion"], [substitutions, deletions, insertions], color=["#6366f1", "#0ea5e9", "#dc2626"])
    axes[1, 1].set_title("Standard Greedy Error Counts")
    axes[1, 1].tick_params(axis="x", rotation=12)
    for index, value in enumerate([substitutions, deletions, insertions]):
        axes[1, 1].text(index, value + 200, f"{value:,}", ha="center", fontsize=9)

    fig.suptitle("Capped Ramp 0 → 0.4737: Preliminary Corrected Epoch-1 Diagnostics", fontsize=14, weight="bold")
    fig.text(
        0.5,
        0.01,
        "Preliminary only — training was in teacher-forcing warmup; do not use as the final capped-schedule result.",
        ha="center",
        fontsize=9,
        color="#b91c1c",
        weight="bold",
    )
    fig.subplots_adjust(bottom=0.08, top=0.90)
    finish_figure(fig, "05_preliminary_corrected_epoch1_diagnostics.png")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    plot_legacy_cer(runs)
    plot_legacy_schedules(runs)
    plot_legacy_best_summary(runs)
    plot_schedule_design()
    plot_preliminary_diagnostics()
    print(f"Generated 5 figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
