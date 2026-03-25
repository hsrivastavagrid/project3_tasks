from pathlib import Path
from textwrap import fill

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "reports"
BENCHMARK_CSV = ROOT / "outputs" / "task1_full_benchmark.csv"
PDF_PATH = OUTPUT_DIR / "task1_report.pdf"


def add_wrapped_text(fig, x, y, text, width=92, size=10, weight=None):
    fig.text(x, y, fill(text, width=width), fontsize=size, va="top", ha="left", weight=weight)


def build_page_one(df: pd.DataFrame) -> plt.Figure:
    latency = df.pivot(index="Rank", columns="Resolution", values="Latency (s)").reindex(
        index=[4, 8, 16], columns=["256px", "384px", "512px"]
    )
    quality = df.pivot(index="Rank", columns="Resolution", values="Quality_Score").reindex(
        index=[4, 8, 16], columns=["256px", "384px", "512px"]
    )

    fig = plt.figure(figsize=(8.27, 11.69))
    gs = fig.add_gridspec(
        24,
        2,
        left=0.06,
        right=0.96,
        top=0.96,
        bottom=0.05,
        hspace=0.9,
        wspace=0.35,
    )

    fig.text(
        0.06,
        0.975,
        "Task 1 Report: Multi-Resolution LoRA Training and Inference Pipeline",
        fontsize=16,
        weight="bold",
        va="top",
    )

    fig.text(0.06, 0.93, "Task Description", fontsize=12, weight="bold", va="top")
    add_wrapped_text(
        fig,
        0.06,
        0.905,
        (
            "Implemented a progressive Stable Diffusion 1.5 LoRA workflow that trains at 256px first "
            "and then continues at 512px, supports rank 4/8/16 adapters, benchmarks inference on Apple "
            "Silicon MPS, and exposes dynamic rank selection plus A/B comparison against raw SDXL."
        ),
    )

    fig.text(0.06, 0.83, "Procedure", fontsize=12, weight="bold", va="top")
    procedure = [
        "Prepared paired image-caption style data and loaded it with a resolution-switchable dataset.",
        "Trained LoRA adapters progressively: Phase 1 at 256px for structure, Phase 2 at 512px for detail.",
        "Saved separate adapters for rank 4, rank 8, and rank 16 under outputs/progressive_lora/.",
        "Benchmarked latency and CLIP quality at 256px, 384px, and 512px with a fixed seed.",
        "Added a Streamlit auto-selector that chooses rank from available system memory.",
    ]
    y = 0.805
    for item in procedure:
        add_wrapped_text(fig, 0.07, y, f"- {item}", width=70, size=10)
        y -= 0.05

    fig.text(0.06, 0.54, "Technical Implementation Details", fontsize=12, weight="bold", va="top")
    details = [
        "Training: scripts/run_progressive_train.py with ProgressiveStyleDataset hot-swapping 256px -> 512px.",
        "Inference/hot-swap: src/models/peft_router.py for adapter loading, routing, and blending.",
        "Benchmarking: scripts/run_task1_benchmark.py records latency and CLIP quality across rank/resolution.",
        "UI: app.py now performs dynamic RAM-aware rank selection before loading the adapter.",
    ]
    y = 0.515
    for item in details:
        add_wrapped_text(fig, 0.07, y, f"- {item}", width=70, size=10)
        y -= 0.045

    fig.text(0.55, 0.93, "Results", fontsize=12, weight="bold", va="top")

    ax1 = fig.add_subplot(gs[4:10, 1])
    im1 = ax1.imshow(latency.values, cmap="Blues")
    ax1.set_title("Latency Matrix (seconds)", fontsize=11)
    ax1.set_xticks(range(len(latency.columns)))
    ax1.set_xticklabels(latency.columns, fontsize=9)
    ax1.set_yticks(range(len(latency.index)))
    ax1.set_yticklabels([str(x) for x in latency.index], fontsize=9)
    ax1.set_xlabel("Resolution", fontsize=9)
    ax1.set_ylabel("Rank", fontsize=9)
    for i in range(latency.shape[0]):
        for j in range(latency.shape[1]):
            ax1.text(j, i, f"{latency.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(gs[11:17, 1])
    im2 = ax2.imshow(quality.values, cmap="Oranges")
    ax2.set_title("CLIP Quality Matrix", fontsize=11)
    ax2.set_xticks(range(len(quality.columns)))
    ax2.set_xticklabels(quality.columns, fontsize=9)
    ax2.set_yticks(range(len(quality.index)))
    ax2.set_yticklabels([str(x) for x in quality.index], fontsize=9)
    ax2.set_xlabel("Resolution", fontsize=9)
    ax2.set_ylabel("Rank", fontsize=9)
    for i in range(quality.shape[0]):
        for j in range(quality.shape[1]):
            ax2.text(j, i, f"{quality.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    fig.text(0.55, 0.32, "Key Findings", fontsize=12, weight="bold", va="top")
    findings = [
        "Rank 8 produced the best quality-speed trade-off overall.",
        "At 384px and 512px, rank 8 delivered the top CLIP scores (28.14 and 28.24).",
        "Latency at 512px was similar across ranks, so higher quality did not incur a major penalty.",
        "Rank 4 remained competitive at 256px, making it a reasonable lightweight fallback.",
    ]
    y = 0.295
    for item in findings:
        add_wrapped_text(fig, 0.56, y, f"- {item}", width=42, size=10)
        y -= 0.05

    fig.text(0.06, 0.08, "Evidence screenshots are provided on page 2.", fontsize=9, style="italic")
    return fig


def build_page_two(df: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(8.27, 11.69))
    gs = fig.add_gridspec(
        28,
        3,
        left=0.06,
        right=0.96,
        top=0.96,
        bottom=0.05,
        hspace=0.5,
        wspace=0.25,
    )

    fig.text(0.06, 0.975, "Task 1 Evidence (Screenshots)", fontsize=16, weight="bold", va="top")

    image_specs = [
        ("outputs/benchmark_r4_256px.png", "Rank 4 @ 256px"),
        ("outputs/benchmark_r8_256px.png", "Rank 8 @ 256px"),
        ("outputs/benchmark_r16_256px.png", "Rank 16 @ 256px"),
        ("outputs/benchmark_r4_512px.png", "Rank 4 @ 512px"),
        ("outputs/benchmark_r8_512px.png", "Rank 8 @ 512px"),
        ("outputs/benchmark_r16_512px.png", "Rank 16 @ 512px"),
    ]

    for idx, (rel_path, title) in enumerate(image_specs):
        row = 2 + (idx // 3) * 8
        col = idx % 3
        ax = fig.add_subplot(gs[row : row + 7, col])
        img = mpimg.imread(ROOT / rel_path)
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.text(0.06, 0.36, "Results Summary", fontsize=12, weight="bold", va="top")

    summary = pd.DataFrame(
        [
            ["Best latency", "Rank 8 @ 256px", "2.73 s"],
            ["Best CLIP score", "Rank 8 @ 512px", "28.24"],
            ["Best mid-res trade-off", "Rank 8 @ 384px", "6.61 s / 28.14"],
            ["Lightweight fallback", "Rank 4 @ 256px", "3.01 s / 28.06"],
        ],
        columns=["Metric", "Configuration", "Observed Result"],
    )

    ax_table = fig.add_subplot(gs[20:25, :])
    ax_table.axis("off")
    table = ax_table.table(
        cellText=summary.values,
        colLabels=summary.columns,
        cellLoc="left",
        colLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)

    fig.text(0.06, 0.16, "Conclusion", fontsize=12, weight="bold", va="top")
    add_wrapped_text(
        fig,
        0.06,
        0.135,
        (
            "Task 1 is effectively complete as a working engineering pipeline. The project now supports "
            "progressive LoRA training, memory-aware adapter selection, benchmarked MPS inference, "
            "hot-swappable adapters, and SD 1.5 vs SDXL A/B comparison in Streamlit."
        ),
        width=105,
    )

    fig.text(
        0.06,
        0.06,
        "Primary files: scripts/run_progressive_train.py, scripts/run_task1_benchmark.py, app.py, src/models/peft_router.py",
        fontsize=8.5,
    )
    return fig


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(BENCHMARK_CSV)

    with PdfPages(PDF_PATH) as pdf:
        fig1 = build_page_one(df)
        pdf.savefig(fig1)
        plt.close(fig1)

        fig2 = build_page_two(df)
        pdf.savefig(fig2)
        plt.close(fig2)

    print(f"Saved Task 1 report to {PDF_PATH}")


if __name__ == "__main__":
    main()
