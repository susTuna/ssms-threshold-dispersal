"""Generate IEEE-ready, colorblind-safe figures from 30-trial benchmark CSV results."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"

# Okabe-Ito colorblind-safe palette
STYLE = {
    "SSMS (This work)": {"color": "#0072B2", "marker": "o", "ls": "-"},
    "AONT-RS": {"color": "#009E73", "marker": "s", "ls": "--"},
    "AES-Repl": {"color": "#E69F00", "marker": "^", "ls": "-."},
    "SSS-Only": {"color": "#D55E00", "marker": "D", "ls": ":"},
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_storage_amplification() -> None:
    rows = _read_csv(RESULTS_DIR / "threshold_scaling.csv")
    configs = ["(2,3)", "(3,5)", "(4,7)", "(6,10)"]
    schemes = ["SSMS (This work)", "AONT-RS", "AES-Repl", "SSS-Only"]

    x = np.arange(len(configs))
    width = 0.19
    fig, ax = plt.subplots(figsize=(3.5, 2.35), constrained_layout=True)

    for idx, name in enumerate(schemes):
        vals = [
            float(
                next(
                    r["amplification"]
                    for r in rows
                    if r["scheme"] == name and f"({r['k']},{r['n']})" == cfg
                )
            )
            for cfg in configs
        ]
        bars = ax.bar(
            x + (idx - 1.5) * width,
            vals,
            width,
            label=name,
            color=STYLE[name]["color"],
            edgecolor="black",
            linewidth=0.4,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.15,
                f"{v:.2f}x",
                ha="center",
                va="bottom",
                fontsize=6.2,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_xlabel("Threshold Configuration (k, n)")
    ax.set_ylabel("Storage Amplification (x)")
    ax.set_ylim(0, 12.2)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, loc="upper left", ncol=2)
    fig.savefig(FIG_DIR / "fig_storage_amplification.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_storage_amplification.png", dpi=300)
    plt.close(fig)


def plot_throughput_scaling() -> None:
    rows = _read_csv(RESULTS_DIR / "size_scaling.csv")
    sizes = [1, 5, 10, 25]
    schemes = ["SSMS (This work)", "AONT-RS", "AES-Repl", "SSS-Only"]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=False, constrained_layout=True)
    for ax, mean_k, std_k, title in [
        (axes[0], "split_ms_mean", "split_ms_std", "(a) Split / Encrypt Throughput"),
        (axes[1], "rec_ms_mean", "rec_ms_std", "(b) Worst-Case Recovery Throughput"),
    ]:
        for name in schemes:
            vals, errs = [], []
            for sz in sizes:
                r = next(
                    r for r in rows if r["scheme"] == name and int(r["size_mib"]) == sz
                )
                mean_ms = float(r[mean_k])
                std_ms = float(r[std_k])
                mbps = sz / (mean_ms / 1000.0)
                # First-order error propagation for throughput SD
                mbps_sd = mbps * (std_ms / mean_ms)
                vals.append(mbps)
                errs.append(mbps_sd)
            st = STYLE[name]
            ax.errorbar(
                sizes,
                vals,
                yerr=errs,
                label=name,
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=1.4,
                markersize=4.5,
                capsize=2.2,
            )
        ax.set_title(title)
        ax.set_xlabel("Input File Size (MiB)")
        ax.set_xticks(sizes)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Throughput (MiB/s)")
    axes[1].set_ylabel("Throughput (MiB/s)")
    axes[1].legend(frameon=True, loc="center right")
    fig.savefig(FIG_DIR / "fig_throughput.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_throughput.png", dpi=300)
    plt.close(fig)


def plot_threshold_latency() -> None:
    rows = _read_csv(RESULTS_DIR / "threshold_scaling.csv")
    configs = ["(2,3)", "(3,5)", "(4,7)", "(6,10)"]
    schemes = ["SSMS (This work)", "AONT-RS", "AES-Repl", "SSS-Only"]
    x = np.arange(len(configs))

    # Independent y-axes so panel (b) recovery curves are clearly separated
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=False, constrained_layout=True)
    for ax, mean_k, std_k, title in [
        (axes[0], "split_ms_mean", "split_ms_std", "(a) Split Time (10 MiB File)"),
        (axes[1], "rec_ms_mean", "rec_ms_std", "(b) Worst-Case Recovery Time (10 MiB File)"),
    ]:
        for name in schemes:
            means = [
                float(
                    next(
                        r[mean_k]
                        for r in rows
                        if r["scheme"] == name and f"({r['k']},{r['n']})" == cfg
                    )
                )
                for cfg in configs
            ]
            stds = [
                float(
                    next(
                        r[std_k]
                        for r in rows
                        if r["scheme"] == name and f"({r['k']},{r['n']})" == cfg
                    )
                )
                for cfg in configs
            ]
            st = STYLE[name]
            ax.errorbar(
                x,
                means,
                yerr=stds,
                label=name,
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=1.4,
                markersize=4.5,
                capsize=2.5,
            )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(configs)
        ax.set_xlabel("Threshold Configuration (k, n)")
        ax.set_ylabel("Latency (ms)")
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].legend(frameon=True, loc="upper left")
    fig.savefig(FIG_DIR / "fig_threshold_latency.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_threshold_latency.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_storage_amplification()
    plot_throughput_scaling()
    plot_threshold_latency()
    print("Generated updated Paper 1 figures in", FIG_DIR)
