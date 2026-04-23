"""
Summarize and plot RL HPWL/stress Pareto trade-offs from repeated A/B output.

Input is the repeated_ab_summary.json written by run_rl_stress_reward_repeated_ab.py.
The script writes aggregate Pareto points, per-seed points, a Markdown summary,
and a small frontier plot.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Summarize RL stress/HPWL Pareto trade-offs.")
    p.add_argument("--summary-json", required=True, help="Path to repeated_ab_summary.json.")
    p.add_argument("--out-dir", default="", help="Output directory. Defaults to the summary JSON parent.")
    return p


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pct(value: float | None) -> float | None:
    """Convert fractional delta to percent."""
    return None if value is None else float(value) * 100.0


def plot_pareto(points: list[dict], out_png: Path) -> None:
    """Plot aggregate HPWL/stress deltas with non-dominated points highlighted."""
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.axhline(0.0, color="0.75", linewidth=1)
    ax.axvline(0.0, color="0.75", linewidth=1)

    for point in points:
        if point["arm_name"] == "w000":
            color = "black"
            marker = "s"
        elif str(point.get("pareto_dominated")) == "False":
            color = "tab:blue"
            marker = "o"
        else:
            color = "tab:red"
            marker = "x"
        x = point["hpwl_delta_pct"]
        y = point["stress_delta_pct"]
        ax.scatter([x], [y], color=color, marker=marker, s=80)
        ax.annotate(point["label"], (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)

    frontier = sorted(
        [p for p in points if p["arm_name"] == "w000" or str(p.get("pareto_dominated")) == "False"],
        key=lambda row: row["hpwl_delta_pct"],
    )
    if len(frontier) >= 2:
        ax.plot(
            [p["hpwl_delta_pct"] for p in frontier],
            [p["stress_delta_pct"] for p in frontier],
            color="tab:blue",
            linewidth=1.5,
            alpha=0.8,
        )

    ax.set_xlabel("HPWL mean delta vs baseline (%)")
    ax.set_ylabel("Stress score mean delta vs baseline (%)")
    ax.set_title("RL Stress Reward Pareto Frontier")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    """Run summary generation."""
    args = make_parser().parse_args()
    summary_path = Path(args.summary_json)
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else summary_path.parent / "pareto"
    out_dir.mkdir(parents=True, exist_ok=True)

    aggregate_rows = [
        {
            "arm_name": "w000",
            "label": "baseline",
            "weight": 0.0,
            "hpwl_delta_frac": 0.0,
            "hpwl_delta_pct": 0.0,
            "stress_delta_frac": 0.0,
            "stress_delta_pct": 0.0,
            "quality_delta": 0.0,
            "stress_gain_frac": 0.0,
            "hpwl_cost_frac": 0.0,
            "tradeoff_ratio": None,
            "pareto_dominated": False,
        }
    ]
    for arm_name, item in data.get("by_weight", {}).items():
        hpwl_delta = item.get("mean_hpwl_delta_frac")
        stress_delta = item.get("mean_stress_delta_frac")
        aggregate_rows.append(
            {
                "arm_name": arm_name,
                "label": f"w={item.get('weight')}",
                "weight": item.get("weight"),
                "hpwl_delta_frac": hpwl_delta,
                "hpwl_delta_pct": pct(hpwl_delta),
                "stress_delta_frac": stress_delta,
                "stress_delta_pct": pct(stress_delta),
                "quality_delta": item.get("mean_quality_delta"),
                "stress_gain_frac": item.get("mean_stress_gain_frac"),
                "hpwl_cost_frac": item.get("mean_hpwl_cost_frac"),
                "tradeoff_ratio": item.get("mean_tradeoff_ratio"),
                "pareto_dominated": item.get("pareto_dominated"),
                "num_stress_down": item.get("num_stress_down"),
                "num_joint_hpwl_stress_regression": item.get("num_joint_hpwl_stress_regression"),
                "num_pareto_dominated": item.get("num_pareto_dominated"),
            }
        )

    per_seed_rows = []
    for row in data.get("per_seed_weight", []):
        hpwl_delta = row.get("hpwl_mean_delta_frac")
        stress_delta = row.get("stress_mean_delta_frac")
        per_seed_rows.append(
            {
                "seed": row.get("seed"),
                "arm_name": row.get("arm_name"),
                "weight": row.get("weight"),
                "hpwl_mean": row.get("treatment_hpwl_mean"),
                "placement_quality_mean": row.get("treatment_quality_mean"),
                "stress_score_v2plus_mean": row.get("treatment_stress_mean"),
                "hpwl_delta_frac": hpwl_delta,
                "hpwl_delta_pct": pct(hpwl_delta),
                "stress_delta_frac": stress_delta,
                "stress_delta_pct": pct(stress_delta),
                "quality_delta": row.get("quality_mean_delta"),
                "stress_gain_frac": row.get("stress_gain_frac"),
                "hpwl_cost_frac": row.get("hpwl_cost_frac"),
                "tradeoff_ratio": row.get("tradeoff_ratio"),
                "pareto_dominated": row.get("pareto_dominated"),
                "joint_hpwl_stress_regression": row.get("joint_hpwl_stress_regression"),
                "strict_pass_gate": row.get("pass_gate"),
            }
        )

    write_csv(out_dir / "pareto_points.csv", aggregate_rows)
    write_csv(out_dir / "pareto_per_seed_points.csv", per_seed_rows)
    plot_pareto(aggregate_rows, out_dir / "pareto_frontier.png")

    candidate_weights = data.get("decision", {}).get("pareto_candidate_weights", [])
    lines = [
        "# RL Stress Reward Pareto Summary",
        "",
        f"Source summary: `{summary_path}`",
        f"Pareto candidate weights: `{candidate_weights}`",
        "",
        "## Aggregate Points",
        "",
        "| Arm | Weight | HPWL delta % | Stress delta % | Quality delta | Tradeoff ratio | Dominated |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in aggregate_rows:
        lines.append(
            "| "
            f"{row['arm_name']} | "
            f"{row['weight']} | "
            f"{row['hpwl_delta_pct']} | "
            f"{row['stress_delta_pct']} | "
            f"{row['quality_delta']} | "
            f"{row['tradeoff_ratio']} | "
            f"{row['pareto_dominated']} |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- `pareto_points.csv`: `{out_dir / 'pareto_points.csv'}`",
            f"- `pareto_per_seed_points.csv`: `{out_dir / 'pareto_per_seed_points.csv'}`",
            f"- `pareto_frontier.png`: `{out_dir / 'pareto_frontier.png'}`",
        ]
    )
    (out_dir / "pareto_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote Pareto summary to: {out_dir}")


if __name__ == "__main__":
    main()
