"""
Task 2: Automated Failure Case Detection & Gallery Generation

Identifies the lowest-scoring prompts/seeds based on style consistency
and generates a visual failure case gallery for debugging.

Outputs:
- failures_catalog.csv: Sorted by worst consistency score
- failure_gallery.html: Visual grid of failure cases
"""

import argparse
import csv
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
from PIL import Image
import json


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 2: Failure Case Detection & Gallery")
    parser.add_argument(
        "--eval_csv",
        type=str,
        default="outputs/evaluation_scores.csv",
        help="Path to evaluation results CSV"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default="outputs",
        help="Base directory containing generated eval images"
    )
    parser.add_argument(
        "--output_catalog",
        type=str,
        default="outputs/task2_failures_catalog.csv",
        help="Output CSV with failure cases sorted by severity"
    )
    parser.add_argument(
        "--output_html",
        type=str,
        default="outputs/task2_failure_gallery.html",
        help="Output HTML gallery visualization"
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=10.0,
        help="Bottom percentile to flag as failure (e.g., 10 = bottom 10%)"
    )
    return parser.parse_args()


# Matches the prompts used in scripts/run_evaluation.py
PROMPT_LIBRARY = [
    "A highly detailed portrait of a young warrior with spiky hair",
    "A close-up of a girl with large expressive eyes crying",
    "A sprawling futuristic city skyline with flying cars",
    "A tranquil Japanese garden with a koi pond and cherry blossoms",
    "An intense action scene with swords clashing and sparks flying",
    "A cozy interior of a messy bedroom with a computer desk",
    "A towering giant robot mecha standing in a desert",
    "A magical floating island in the sky",
    "An abstract swirl of dark energy and light magic",
    "A simple cup of coffee steaming on a wooden table"
]


def load_evaluation_results(csv_path: str) -> pd.DataFrame:
    """Loads evaluation scores CSV."""
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Evaluation CSV not found at {csv_path}")
    
    df = pd.read_csv(csv_path)
    return df


def identify_failure_cases(df: pd.DataFrame, percentile: float = 10.0) -> pd.DataFrame:
    """
    Identifies failure cases as the bottom percentile of style consistency scores.
    
    Returns sorted DataFrame with worst cases first.
    """
    threshold = df["Style_Consistency"].quantile(percentile / 100.0)
    
    failures = df[df["Style_Consistency"] <= threshold].copy()
    failures = failures.sort_values("Style_Consistency", ascending=True)
    
    # Add a severity label
    failures["Severity"] = failures["Style_Consistency"].apply(
        lambda x: "Critical" if x < threshold * 0.5 else "High" if x < threshold * 0.75 else "Medium"
    )

    # Annotate failure cases with prompt text
    failures["Prompt_Text"] = failures["Prompt_ID"].apply(
        lambda pid: PROMPT_LIBRARY[int(pid)] if 0 <= int(pid) < len(PROMPT_LIBRARY) else "Unknown prompt"
    )
    
    return failures


def save_failure_catalog(failures: pd.DataFrame, output_path: str) -> None:
    """Saves failure cases to CSV with additional metadata."""
    # Reconstruct image filenames
    failures["Image_Path"] = failures.apply(
        lambda row: f"eval_p{int(row['Prompt_ID'])}_s{int(row['Seed'])}.png",
        axis=1
    )
    
    catalog = failures[[
        "Prompt_ID",
        "Prompt_Text",
        "Seed",
        "Image_Path",
        "Style_Consistency",
        "Prompt_Adherence",
        "Latency",
        "Severity"
    ]].copy()
    
    catalog.to_csv(output_path, index=False)
    print(f"✅ Failure catalog saved to {output_path}")


def generate_html_gallery(failures: pd.DataFrame, image_dir: str, output_path: str) -> None:
    """
    Generates an interactive HTML gallery of failure cases with visual thumbnails.
    """
    html_parts = [
        """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Task 2: Failure Case Gallery</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    background: #f5f5f5;
                    margin: 20px;
                    color: #333;
                }
                h1 {
                    color: #e74c3c;
                    text-align: center;
                }
                .gallery {
                    display: grid;
                    grid-template-columns: repeat(auto-fill, minmax(350px, 1fr));
                    gap: 20px;
                    margin-top: 30px;
                }
                .failure-card {
                    background: white;
                    border-radius: 8px;
                    overflow: hidden;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                    transition: transform 0.2s;
                }
                .failure-card:hover {
                    transform: translateY(-5px);
                    box-shadow: 0 4px 16px rgba(0,0,0,0.2);
                }
                .card-image {
                    width: 100%;
                    height: 240px;
                    object-fit: cover;
                    background: #ddd;
                }
                .card-content {
                    padding: 15px;
                }
                .card-title {
                    font-weight: bold;
                    margin-bottom: 10px;
                    font-size: 14px;
                    color: #2c3e50;
                }
                .metrics-row {
                    display: flex;
                    justify-content: space-between;
                    margin: 5px 0;
                    font-size: 12px;
                }
                .metric-label {
                    color: #7f8c8d;
                    font-weight: bold;
                }
                .metric-value {
                    color: #2c3e50;
                    font-family: monospace;
                }
                .severity-critical {
                    background: #e74c3c;
                    color: white;
                    padding: 5px 10px;
                    border-radius: 4px;
                    font-size: 11px;
                    font-weight: bold;
                    display: inline-block;
                    margin-top: 8px;
                }
                .severity-high {
                    background: #f39c12;
                    color: white;
                    padding: 5px 10px;
                    border-radius: 4px;
                    font-size: 11px;
                    font-weight: bold;
                    display: inline-block;
                    margin-top: 8px;
                }
                .severity-medium {
                    background: #f1c40f;
                    color: #333;
                    padding: 5px 10px;
                    border-radius: 4px;
                    font-size: 11px;
                    font-weight: bold;
                    display: inline-block;
                    margin-top: 8px;
                }
                .summary {
                    background: white;
                    padding: 20px;
                    border-radius: 8px;
                    margin-bottom: 20px;
                    text-align: center;
                }
                .summary h2 {
                    color: #e74c3c;
                    margin: 0 0 15px 0;
                }
                .stats {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                    gap: 15px;
                    text-align: center;
                }
                .stat-box {
                    background: #f9f9f9;
                    padding: 15px;
                    border-radius: 4px;
                    border-left: 4px solid #e74c3c;
                }
                .stat-value {
                    font-size: 24px;
                    font-weight: bold;
                    color: #e74c3c;
                }
                .stat-label {
                    font-size: 12px;
                    color: #7f8c8d;
                    margin-top: 5px;
                }
            </style>
        </head>
        <body>
            <h1>🚨 Task 2: Failure Case Gallery</h1>
            <div class="summary">
                <h2>Analysis Summary</h2>
                <div class="stats">
        """
    ]
    
    # Add summary statistics
    total_failures = len(failures)
    critical = len(failures[failures["Severity"] == "Critical"])
    high = len(failures[failures["Severity"] == "High"])
    avg_consistency = failures["Style_Consistency"].mean()
    
    html_parts.append(f"""
                    <div class="stat-box">
                        <div class="stat-value">{total_failures}</div>
                        <div class="stat-label">Total Failures</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">{critical}</div>
                        <div class="stat-label">Critical Cases</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">{high}</div>
                        <div class="stat-label">High Severity</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">{avg_consistency:.3f}</div>
                        <div class="stat-label">Avg Consistency</div>
                    </div>
                </div>
            </div>
            <div class="gallery">
    """)
    
    # Generate cards for each failure
    image_dir = Path(image_dir)
    
    for idx, row in failures.iterrows():
        img_filename = f"eval_p{int(row['Prompt_ID'])}_s{int(row['Seed'])}.png"
        img_path = image_dir / img_filename
        
        # Check if image exists
        if not img_path.exists():
            continue
        
        # Convert to relative path for HTML
        img_rel_path = f"../{img_filename}" if image_dir.name == "outputs" else img_filename
        
        severity = row.get("Severity", "Unknown")
        severity_class = f"severity-{severity.lower()}"
        
        prompt_text = row.get('Prompt_Text', 'Unknown prompt')
        html_parts.append(f"""
                <div class="failure-card">
                    <img src="{img_rel_path}" alt="Failure case" class="card-image" onerror="this.style.display='none'">
                    <div class="card-content">
                        <div class="card-title">
                            Prompt {int(row['Prompt_ID'])} | Seed {int(row['Seed'])}
                        </div>
                        <div class="metrics-row">
                            <span class="metric-label">Prompt Text:</span>
                            <span class="metric-value">{prompt_text}</span>
                        </div>
                        <div class="metrics-row">
                            <span class="metric-label">Style Consistency:</span>
                            <span class="metric-value">{row['Style_Consistency']:.4f}</span>
                        </div>
                        <div class="metrics-row">
                            <span class="metric-label">Prompt Adherence:</span>
                            <span class="metric-value">{row['Prompt_Adherence']:.4f}</span>
                        </div>
                        <div class="metrics-row">
                            <span class="metric-label">Latency:</span>
                            <span class="metric-value">{row['Latency']:.2f}s</span>
                        </div>
                        <span class="{severity_class}">{severity}</span>
                    </div>
                </div>
        """)
    
    html_parts.append("""
            </div>
        </body>
        </html>
    """)
    
    html_content = "\n".join(html_parts)
    
    with open(output_path, "w") as f:
        f.write(html_content)
    
    print(f"✅ Failure gallery HTML saved to {output_path}")


def main() -> None:
    args = get_args()
    
    # Create output directories
    Path(args.output_catalog).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_html).parent.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("🚨 TASK 2: FAILURE CASE DETECTION & GALLERY GENERATION")
    print("=" * 70)
    
    # Load evaluation results
    print(f"\n📂 Loading evaluation data from {args.eval_csv}...")
    df = load_evaluation_results(args.eval_csv)
    print(f"   Loaded {len(df)} evaluation results")
    print(f"   Style Consistency range: {df['Style_Consistency'].min():.4f} - {df['Style_Consistency'].max():.4f}")
    
    # Identify failures
    print(f"\n🔍 Identifying bottom {args.percentile}% of cases (failure threshold)...")
    failures = identify_failure_cases(df, args.percentile)
    print(f"   Found {len(failures)} failure cases")
    
    if len(failures) > 0:
        print(f"   Severity breakdown:")
        for severity in ["Critical", "High", "Medium"]:
            count = len(failures[failures["Severity"] == severity])
            if count > 0:
                print(f"     - {severity}: {count} cases")
    
    # Save catalog
    print(f"\n💾 Saving failure catalog...")
    save_failure_catalog(failures, args.output_catalog)
    
    # Generate HTML gallery
    print(f"\n🎨 Generating HTML failure gallery...")
    generate_html_gallery(failures, args.image_dir, args.output_html)
    
    # Print top 5 worst cases
    print(f"\n📊 Top 5 Worst Cases:")
    print("-" * 70)
    for idx, (i, row) in enumerate(failures.head(5).iterrows()):
        print(f"{idx+1}. Prompt {int(row['Prompt_ID'])}, Seed {int(row['Seed'])}")
        print(f"   Style Consistency: {row['Style_Consistency']:.4f} [{row['Severity']}]")
        print(f"   Prompt Adherence: {row['Prompt_Adherence']:.4f}")
    
    print("\n" + "=" * 70)
    print("✅ Failure detection complete!")
    print(f"📈 View failures catalog:  {args.output_catalog}")
    print(f"🌐 View gallery HTML:      {args.output_html}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
