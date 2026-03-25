"""
Task 1: Enhanced Benchmarking with Quality vs. Rank Trade-off Analysis

This script benchmarks LoRA inference across:
- Ranks: 4, 8, 16
- Resolutions: 256, 384, 512px
- Metrics: Latency, CLIP Quality Score, Inference Memory Peak

Generates:
- CSV results table
- Trade-off curve visualizations (Latency vs Quality, Memory vs Rank)
- Comprehensive analysis report
"""

import argparse
import gc
import time
from pathlib import Path
from typing import List, Tuple, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enhanced Task 1 Benchmark: Latency, Quality, Memory Trade-offs"
    )
    parser.add_argument(
        "--lora_dir",
        type=str,
        default="outputs/progressive_lora",
        help="Base directory containing trained LoRAs",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="outputs/task1_enhanced_benchmark.csv",
        help="Output CSV path for results",
    )
    parser.add_argument(
        "--output_plot",
        type=str,
        default="outputs/task1_tradeoff_curves.png",
        help="Output visualization path",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="A highly detailed manga drawing of a futuristic city skyline, intricate architectural details",
        help="Test prompt",
    )
    parser.add_argument("--steps", type=int, default=20, help="Inference steps per test")
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    return parser.parse_args()


def measure_memory_peak(device: torch.device) -> float:
    """Returns peak memory usage in GB on the device."""
    if device.type == "mps":
        # MPS doesn't expose peak memory directly; estimate from current usage
        return 0.0
    elif device.type == "cuda":
        return torch.cuda.max_memory_allocated() / (1024**3)
    return 0.0


def benchmark_rank_resolution(
    router,
    prompt: str,
    resolution: int,
    adapter_name: str,
    steps: int,
    device: torch.device,
) -> Tuple[float, float, float]:
    """
    Benchmarks a single rank/resolution combination.
    
    Returns:
        (latency_seconds, clip_quality_score, memory_gb)
    """
    # Warm-up run (discard)
    _, _ = router.generate_and_benchmark(prompt, resolution, adapter_name, steps=5)

    # Actual measurement run
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start_time = time.time()
    image, latency = router.generate_and_benchmark(
        prompt, resolution, adapter_name, steps=steps
    )

    if device.type == "mps":
        torch.mps.synchronize()

    # Measure quality using CLIP
    quality_score = 0.0
    try:
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(
            device
        )
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        inputs = clip_processor(
            text=[prompt], images=image, return_tensors="pt", padding=True
        ).to(device)
        with torch.no_grad():
            outputs = clip_model(**inputs)
        quality_score = float(outputs.logits_per_image[0][0].item())

        del clip_model
        del clip_processor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as e:
        print(f"  ⚠️ CLIP scoring failed: {e}")
        quality_score = 0.0

    # Memory measurement
    memory_gb = measure_memory_peak(device)

    return latency, quality_score, memory_gb


def main() -> None:
    import sys
    from pathlib import Path as PathlibPath
    
    # Add parent directory to path for imports
    script_dir = PathlibPath(__file__).resolve().parent
    repo_root = script_dir.parent
    sys.path.insert(0, str(repo_root))
    
    args = get_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # Import the router
    from src.models.peft_router import DynamicLoRARouter

    print("\n" + "=" * 70)
    print("🔬 TASK 1: ENHANCED BENCHMARKING - QUALITY VS. RANK TRADE-OFFS")
    print("=" * 70)

    target_ranks: List[int] = [4, 8, 16]
    target_resolutions: List[int] = [256, 384, 512]

    router = DynamicLoRARouter()

    # Pre-load all adapters
    available_adapters = []
    for rank in target_ranks:
        adapter_path = Path(args.lora_dir) / f"lora_rank_{rank}"
        adapter_name = f"rank_{rank}"

        if adapter_path.exists():
            router.load_adapter(str(adapter_path), adapter_name=adapter_name)
            available_adapters.append(adapter_name)
        else:
            print(f"⚠️ Warning: Weights for Rank {rank} not found at {adapter_path}")

    if not available_adapters:
        print("❌ Error: No LoRA weights found. Run training first!")
        return

    # Execute benchmark matrix
    results = []
    total_tests = len(available_adapters) * len(target_resolutions)
    test_num = 1

    print(f"\n📊 Benchmarking {len(available_adapters)} ranks × {len(target_resolutions)} resolutions")
    print(f"   = {total_tests} tests @ {args.steps} inference steps each\n")

    for adapter_name in sorted(available_adapters):
        rank = int(adapter_name.split("_")[1])

        for res in target_resolutions:
            print(
                f"[{test_num}/{total_tests}] {adapter_name.upper():12} @ {res}×{res}px ... ",
                end="",
                flush=True,
            )

            latency, quality, memory = benchmark_rank_resolution(
                router, args.prompt, res, adapter_name, args.steps, device
            )

            results.append(
                {
                    "Rank": rank,
                    "Resolution": res,
                    "Latency_Seconds": round(latency, 4),
                    "CLIP_Quality": round(quality, 4),
                    "Memory_GB": round(memory, 2),
                    "Steps": args.steps,
                }
            )

            print(f"✅ Latency: {latency:.2f}s | Quality: {quality:.4f}")
            test_num += 1

    # Save results
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"\n✅ Results saved to {output_csv}")

    # Generate visualizations
    generate_tradeoff_plots(df, args.output_plot)

    # Print summary tables
    print_summary_tables(df)


def generate_tradeoff_plots(df: pd.DataFrame, output_path: str) -> None:
    """Creates comprehensive trade-off visualization."""
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Task 1: LoRA Rank vs. Resolution Trade-offs", fontsize=16, weight="bold"
    )

    # ==== Plot 1: Latency Heatmap (Rank × Resolution) ====
    latency_pivot = df.pivot(index="Rank", columns="Resolution", values="Latency_Seconds")
    sns.heatmap(
        latency_pivot,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        ax=axes[0, 0],
        cbar_kws={"label": "Seconds"},
    )
    axes[0, 0].set_title("Inference Latency (seconds)", weight="bold")
    axes[0, 0].set_xlabel("Resolution (px)")
    axes[0, 0].set_ylabel("LoRA Rank")

    # ==== Plot 2: Quality Heatmap (Rank × Resolution) ====
    quality_pivot = df.pivot(index="Rank", columns="Resolution", values="CLIP_Quality")
    sns.heatmap(
        quality_pivot,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        ax=axes[0, 1],
        cbar_kws={"label": "CLIP Score"},
    )
    axes[0, 1].set_title("Output Quality (CLIP Score)", weight="bold")
    axes[0, 1].set_xlabel("Resolution (px)")
    axes[0, 1].set_ylabel("LoRA Rank")

    # ==== Plot 3: Latency vs. Quality Trade-off Curve ====
    for rank in sorted(df["Rank"].unique()):
        rank_data = df[df["Rank"] == rank].sort_values("Resolution")
        axes[1, 0].plot(
            rank_data["Latency_Seconds"],
            rank_data["CLIP_Quality"],
            marker="o",
            linewidth=2,
            label=f"Rank {rank}",
            markersize=8,
        )
        # Annotate resolution on each point
        for _, row in rank_data.iterrows():
            axes[1, 0].annotate(
                f"{int(row['Resolution'])}px",
                (row["Latency_Seconds"], row["CLIP_Quality"]),
                fontsize=8,
                xytext=(5, 5),
                textcoords="offset points",
            )

    axes[1, 0].set_xlabel("Latency (seconds)", weight="bold")
    axes[1, 0].set_ylabel("CLIP Quality Score", weight="bold")
    axes[1, 0].set_title("Latency vs. Quality Trade-off", weight="bold")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # ==== Plot 4: Memory vs. Rank ====
    memory_by_rank = df.groupby("Rank")["Memory_GB"].mean()
    if len(memory_by_rank) > 0 and memory_by_rank.sum() > 0:
        bars = axes[1, 1].bar(memory_by_rank.index, memory_by_rank.values, color="skyblue", edgecolor="navy")
        axes[1, 1].set_xlabel("LoRA Rank", weight="bold")
        axes[1, 1].set_ylabel("Memory Usage (GB)", weight="bold")
        axes[1, 1].set_title("Average Memory by Rank", weight="bold")
        axes[1, 1].set_xticks([4, 8, 16])
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                axes[1, 1].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    f"{height:.2f}GB",
                    ha="center",
                    va="bottom",
                )
    else:
        axes[1, 1].text(0.5, 0.5, "Memory data not available\n(MPS does not expose peak memory)", 
                       ha="center", va="center", transform=axes[1, 1].transAxes)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"📊 Visualization saved to {output_path}")
    plt.close()


def print_summary_tables(df: pd.DataFrame) -> None:
    """Prints formatted summary tables."""
    print("\n" + "=" * 70)
    print("📋 BENCHMARK SUMMARY")
    print("=" * 70)

    # Latency matrix
    print("\n🏃 INFERENCE LATENCY (seconds)")
    latency_matrix = df.pivot(index="Rank", columns="Resolution", values="Latency_Seconds")
    print(latency_matrix.to_string())

    # Quality matrix
    print("\n⭐ OUTPUT QUALITY (CLIP Score)")
    quality_matrix = df.pivot(index="Rank", columns="Resolution", values="CLIP_Quality")
    print(quality_matrix.to_string())

    # Best configurations
    print("\n🎯 BEST CONFIGURATIONS")
    fastest = df.loc[df["Latency_Seconds"].idxmin()]
    highest_quality = df.loc[df["CLIP_Quality"].idxmax()]
    print(
        f"  ⚡ Fastest:          Rank {int(fastest['Rank'])}, {int(fastest['Resolution'])}px → {fastest['Latency_Seconds']:.3f}s"
    )
    print(
        f"  ⭐ Highest Quality:   Rank {int(highest_quality['Rank'])}, {int(highest_quality['Resolution'])}px → {highest_quality['CLIP_Quality']:.4f}"
    )

    # Rank efficiency analysis
    print("\n💡 RANK EFFICIENCY ANALYSIS")
    for rank in sorted(df["Rank"].unique()):
        rank_data = df[df["Rank"] == rank]
        avg_latency = rank_data["Latency_Seconds"].mean()
        avg_quality = rank_data["CLIP_Quality"].mean()
        print(f"  Rank {int(rank):2d}: Avg Latency {avg_latency:.3f}s | Avg Quality {avg_quality:.4f}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
