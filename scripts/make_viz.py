"""Generate result.png: scatter (size vs accuracy), latency bars, and KD curve."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    runs = ROOT / "runs"
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    with open(runs / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    variants = metrics["variants"]
    distill = metrics["distill_history"]

    fig = plt.figure(figsize=(15, 6))
    gs = fig.add_gridspec(1, 3)

    ax = fig.add_subplot(gs[0, 0])
    color_map = {
        "Teacher (fp32)": "#1f77b4",
        "PTQ INT8 (dyn)": "#ff7f0e",
        "Pruned 50% + FT": "#2ca02c",
        "Student (KD, T=4)": "#d62728",
        "Student (no KD)": "#9467bd",
    }
    for v in variants:
        c = color_map.get(v["name"], "#444")
        ax.scatter(v["size_mb"], v["acc"] * 100, s=140, color=c, edgecolor="black", zorder=3)
        ax.annotate(v["name"], (v["size_mb"], v["acc"] * 100),
                    xytext=(7, 5), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Checkpoint size (MB)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title(f"Pareto front on {metrics['dataset'].upper()}")
    ax.grid(alpha=0.3)
    ax.set_xscale("log")

    ax = fig.add_subplot(gs[0, 1])
    names = [v["name"] for v in variants]
    lats = [v["latency_ms"] for v in variants]
    colors = [color_map.get(n, "#444") for n in names]
    bars = ax.bar(range(len(names)), lats, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(" + FT", "\n+ FT").replace(" (KD, T=4)", "\n(KD)")
                        .replace(" (no KD)", "\n(no KD)").replace(" (dyn)", "\n(dyn)")
                        .replace(" (fp32)", "\n(fp32)") for n in names], fontsize=8)
    ax.set_ylabel("Inference latency (ms, batch=1)")
    ax.set_title("Latency on CPU")
    for b, v in zip(bars, lats, strict=False):
        ax.text(b.get_x() + b.get_width()/2, v + max(lats) * 0.02, f"{v:.2f}",
                ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = fig.add_subplot(gs[0, 2])
    epochs = [d["epoch"] for d in distill]
    kd = [d["student_kd_acc"] * 100 for d in distill]
    base = [d["student_baseline_acc"] * 100 for d in distill]
    ax.plot(epochs, kd, marker="o", color="#d62728", label="Student + KD")
    ax.plot(epochs, base, marker="s", color="#9467bd", label="Student (no KD)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Distillation vs vanilla student")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.suptitle("cnn-compression-lab: PTQ vs pruning vs distillation", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "result.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out / 'result.png'}")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis("off")

    def box(x, y, w, h, label, color):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07",
                                            edgecolor=color, facecolor="white", linewidth=2))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10, color=color)

    box(0.04, 0.45, 0.16, 0.30, "Teacher CNN\n(~600 k params)", "#1f77b4")
    box(0.30, 0.78, 0.18, 0.18, "PTQ INT8\n(dynamic)", "#ff7f0e")
    box(0.30, 0.45, 0.18, 0.18, "Magnitude pruning\n(structured 50% + FT)", "#2ca02c")
    box(0.30, 0.12, 0.18, 0.18, "Knowledge distillation\n(KL divergence + CE, T=4)", "#d62728")
    box(0.62, 0.78, 0.16, 0.18, "smaller checkpoint", "#ff7f0e")
    box(0.62, 0.45, 0.16, 0.18, "fewer filters", "#2ca02c")
    box(0.62, 0.12, 0.16, 0.18, "smaller student", "#d62728")
    box(0.82, 0.45, 0.15, 0.30, "benchmark\nsize / lat / acc", "#444")

    for ys in (0.87, 0.54, 0.21):
        ax.annotate("", xy=(0.30, ys), xytext=(0.20, 0.60), arrowprops=dict(arrowstyle="->", color="#555"))
        ax.annotate("", xy=(0.62, ys), xytext=(0.48, ys), arrowprops=dict(arrowstyle="->", color="#555"))
        ax.annotate("", xy=(0.82, 0.60), xytext=(0.78, ys), arrowprops=dict(arrowstyle="->", color="#555"))

    ax.text(0.5, 0.97, "Architecture: three compression families benchmarked side by side",
            ha="center", fontsize=12, weight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "architecture.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out / 'architecture.png'}")


if __name__ == "__main__":
    main()
