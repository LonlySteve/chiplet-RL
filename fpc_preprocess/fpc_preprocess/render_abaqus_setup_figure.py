"""Render a paper-ready Abaqus setup figure for one selected Phase 4 job.

The figure is intentionally explicit about three things:
1. the actual irregular FPC layout and board mask,
2. the current Abaqus shell-model load/support setup,
3. the mesh20 shell discretization and hotspot location.

This helps communicate both what is already credible in the current pipeline and
where the current model fidelity is still approximate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_JOB_DIR = (
    SCRIPT_DIR
    / "stress_pipeline_v3_reliability"
    / "runs"
    / "v3k_longer_ppo100k_mesh20"
    / "job_layout_perturb_000291__v3_ext_connector_001__m02_layered__gv3_mesh20"
)
DEFAULT_OUT_DIR = (
    SCRIPT_DIR
    / "stress_pipeline_v3_reliability"
    / "analysis"
    / "paper_figures"
)
DEFAULT_LOAD_CASES = (
    SCRIPT_DIR
    / "stress_pipeline_v3_reliability"
    / "inputs"
    / "load_cases"
    / "load_cases_v3_smoke6.csv"
)


COMPONENT_COLORS = {
    "IC": "#d94841",
    "Connector": "#2a9d8f",
    "Passive": "#4f83cc",
    "Other": "#f4a261",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def classify_component(component: dict) -> str:
    comp_type = str(component.get("type", "") or "Other")
    if comp_type in COMPONENT_COLORS:
        return comp_type
    return "Other"


def component_bounds(component: dict) -> tuple[float, float, float, float]:
    x = float(component.get("x_mm", 0.0))
    y = float(component.get("y_mm", 0.0))
    w = float(component.get("w_mm", component.get("width_mm", 0.0)))
    h = float(component.get("h_mm", component.get("length_mm", 0.0)))
    return x, y, w, h


def load_case_rows(path: Path) -> list[dict[str, str]]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = lines[0].split(",")
    rows = []
    for line in lines[1:]:
        parts = line.split(",")
        rows.append(dict(zip(header, parts)))
    return rows


def board_outline(mask: np.ndarray, span_x_mm: float, span_y_mm: float) -> tuple[np.ndarray, np.ndarray]:
    ys = np.linspace(0.0, span_y_mm, mask.shape[0])
    xs = np.linspace(0.0, span_x_mm, mask.shape[1])
    return xs, ys


def draw_mask_outline(ax, mask: np.ndarray, span_x_mm: float, span_y_mm: float, **kwargs) -> None:
    xs, ys = board_outline(mask, span_x_mm, span_y_mm)
    ax.contour(xs, ys, mask, levels=[0.5], **kwargs)


def draw_layout_panel(ax, layout: dict, mask: np.ndarray, span_x_mm: float, span_y_mm: float) -> None:
    ax.imshow(
        np.where(mask > 0.5, 1.0, 0.0),
        extent=[0.0, span_x_mm, span_y_mm, 0.0],
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
        alpha=0.18,
        interpolation="nearest",
    )
    draw_mask_outline(ax, mask, span_x_mm, span_y_mm, colors="#2d2d2d", linewidths=1.5)
    ax.add_patch(
        Rectangle((0.0, 0.0), span_x_mm, span_y_mm, fill=False, linestyle="--", linewidth=1.0, edgecolor="#888888")
    )

    for component in layout.get("components", []):
        x, y, w, h = component_bounds(component)
        comp_type = classify_component(component)
        rect = Rectangle(
            (x, y),
            w,
            h,
            facecolor=COMPONENT_COLORS[comp_type],
            edgecolor="black",
            linewidth=0.25,
            alpha=0.88,
        )
        ax.add_patch(rect)

        refdes = str(component.get("refdes", ""))
        if comp_type in {"IC", "Connector"} or refdes.startswith("ANT"):
            ax.text(
                x + w / 2.0,
                y + h / 2.0,
                refdes,
                ha="center",
                va="center",
                fontsize=5.2,
                color="white",
                fontweight="bold",
            )

    ax.set_title("A. Actual layout + irregular board mask", fontsize=11, fontweight="bold")
    ax.text(
        0.02,
        0.02,
        (
            f"layout_id = {layout['layout_id']}\n"
            f"primary HPWL = {float(layout['hpwl_mm']):.3f} mm\n"
            f"components = {int(layout['n_components'])}"
        ),
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#bbbbbb", "boxstyle": "round,pad=0.25"},
    )


def draw_load_panel(
    ax,
    mask: np.ndarray,
    span_x_mm: float,
    span_y_mm: float,
    load_case: dict,
    bend_scale: float,
) -> None:
    xs = np.linspace(0.0, span_x_mm, 240)
    ys = np.linspace(0.0, span_y_mm, 240)
    xx, yy = np.meshgrid(xs, ys)
    kx = float(load_case.get("k_x_1_per_mm", 0.0))
    ky = float(load_case.get("k_y_1_per_mm", 0.0))
    x_centered = xx - span_x_mm / 2.0
    y_centered = yy - span_y_mm / 2.0
    u3 = bend_scale * (0.5 * kx * x_centered * x_centered + 0.5 * ky * y_centered * y_centered)

    im = ax.imshow(
        u3,
        extent=[0.0, span_x_mm, span_y_mm, 0.0],
        cmap="coolwarm",
        interpolation="bilinear",
        alpha=0.92,
    )
    draw_mask_outline(ax, mask, span_x_mm, span_y_mm, colors="white", linewidths=1.2, linestyles="--")
    ax.add_patch(
        Rectangle((0.0, 0.0), span_x_mm, span_y_mm, fill=False, linestyle="-", linewidth=1.2, edgecolor="#222222")
    )
    ax.plot([0.0, 0.0], [0.0, span_y_mm], color="black", linewidth=4.5, solid_capstyle="butt")
    ax.text(
        0.012,
        0.98,
        "LEFT_EDGE fixed\n(U1/U2/URx/URy/URz = 0)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="black",
        bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "#bbbbbb", "boxstyle": "round,pad=0.25"},
    )
    ax.text(
        0.985,
        0.02,
        (
            f"load_id = {load_case['load_id']}\n"
            f"bc_type = {load_case['bc_type']}\n"
            f"kx = {kx:.4f} 1/mm\n"
            f"ky = {ky:.4f} 1/mm\n"
            f"t_sub_scale = {float(load_case['t_sub_scale']):.3f}\n"
            f"E_pkg_scale = {float(load_case['E_pkg_scale']):.3f}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#bbbbbb", "boxstyle": "round,pad=0.25"},
    )
    ax.set_title("B. Current Abaqus load/support setup", fontsize=11, fontweight="bold")
    return im


def draw_mesh_panel(
    ax,
    layout: dict,
    mask: np.ndarray,
    model_meta: dict,
    response: dict,
) -> None:
    span_x_mm = float(model_meta["board_span_x_mm"])
    span_y_mm = float(model_meta["board_span_y_mm"])
    nx = int(model_meta["nx"])
    ny = int(model_meta["ny"])
    dx = float(model_meta["dx_mm"])
    dy = float(model_meta["dy_mm"])

    ax.add_patch(
        Rectangle((0.0, 0.0), span_x_mm, span_y_mm, facecolor="#fafafa", edgecolor="#222222", linewidth=1.1)
    )
    for ix in range(nx + 1):
        x = ix * dx
        ax.plot([x, x], [0.0, span_y_mm], color="#cfcfcf", linewidth=0.55, zorder=0)
    for iy in range(ny + 1):
        y = iy * dy
        ax.plot([0.0, span_x_mm], [y, y], color="#cfcfcf", linewidth=0.55, zorder=0)

    draw_mask_outline(ax, mask, span_x_mm, span_y_mm, colors="#222222", linewidths=1.4, linestyles="--")

    for component in layout.get("components", []):
        x, y, w, h = component_bounds(component)
        comp_type = classify_component(component)
        rect = Rectangle(
            (x, y),
            w,
            h,
            facecolor=COMPONENT_COLORS[comp_type],
            edgecolor="none",
            alpha=0.28,
        )
        ax.add_patch(rect)

    hotspot_x = float(response["hotspot_x_mm"])
    hotspot_y = float(response["hotspot_y_mm"])
    ax.scatter([hotspot_x], [hotspot_y], s=90, color="#ff006e", marker="*", edgecolors="white", linewidths=0.8, zorder=5)
    ax.text(
        hotspot_x + 1.4,
        hotspot_y - 1.2,
        "stress hotspot",
        fontsize=8,
        color="#7a003c",
        fontweight="bold",
    )
    ax.text(
        0.985,
        0.02,
        (
            f"mesh = {model_meta['mesh_size_mm']:.1f} mm\n"
            f"shell grid = {nx} x {ny}\n"
            f"elements = {int(model_meta['n_elements'])}\n"
            f"nodes = {int(model_meta['n_nodes'])}\n"
            f"sigma_interface_max = {float(response['sigma_interface_max_mpa']):.3f} MPa"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#bbbbbb", "boxstyle": "round,pad=0.25"},
    )
    ax.set_title("C. mesh20 shell mesh + solved hotspot", fontsize=11, fontweight="bold")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render an Abaqus setup figure for one selected job.")
    parser.add_argument("--job-dir", default=str(DEFAULT_JOB_DIR), help="Job directory containing input_snapshot.json.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for PNG/SVG/JSON.")
    parser.add_argument("--load-cases", default=str(DEFAULT_LOAD_CASES), help="CSV listing the six v3 load cases.")
    return parser


def main() -> None:
    args = make_parser().parse_args()

    job_dir = Path(args.job_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_snapshot = read_json(job_dir / "input_snapshot.json")
    model_meta = read_json(job_dir / "generated_model_metadata.json")
    response = read_json(job_dir / "response_summary.json")
    layout = input_snapshot["layout"]
    load_case = input_snapshot["load_case"]
    bend_scale = float(input_snapshot["bend_scale"])

    board_mask = np.load(SCRIPT_DIR / "canvas_mask.npy").astype(np.float32)
    span_x_mm = float(model_meta["board_span_x_mm"])
    span_y_mm = float(model_meta["board_span_y_mm"])

    fig = plt.figure(figsize=(18.2, 6.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.0], wspace=0.18)

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    draw_layout_panel(ax0, layout, board_mask, span_x_mm, span_y_mm)
    im = draw_load_panel(ax1, board_mask, span_x_mm, span_y_mm, load_case, bend_scale)
    draw_mesh_panel(ax2, layout, board_mask, model_meta, response)

    for ax in (ax0, ax1, ax2):
        ax.set_xlim(0.0, span_x_mm)
        ax.set_ylim(span_y_mm, 0.0)
        ax.set_aspect("equal")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")

    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.02)
    cbar.set_label("Prescribed U3 field (model units)", fontsize=9)

    handles = [Patch(facecolor=color, edgecolor="black", label=label) for label, color in COMPONENT_COLORS.items()]
    handles += [
        Line2D([0], [0], color="#2d2d2d", linestyle="--", linewidth=1.4, label="Irregular FPC outline"),
        Line2D([0], [0], color="#888888", linestyle="--", linewidth=1.0, label="Current square solver envelope"),
        Line2D([0], [0], color="#ff006e", marker="*", linewidth=0, markersize=10, label="Solved stress hotspot"),
    ]
    fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.985), frameon=False, fontsize=9)

    all_loads = load_case_rows(Path(args.load_cases))
    load_text = " | ".join(row["load_id"] for row in all_loads)
    fig.text(
        0.5,
        0.01,
        (
            "Phase 4 v3 Abaqus example for current primary layout_perturb_000291. "
            "This figure uses representative load v3_ext_connector_001; full label set uses 6 loads: "
            f"{load_text}."
        ),
        ha="center",
        va="bottom",
        fontsize=9,
    )
    fig.suptitle(
        "Abaqus Setup Visualization: primary layout, load/support condition, and mesh20 discretization",
        fontsize=14,
        fontweight="bold",
        y=0.998,
    )
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.09, top=0.82, wspace=0.18)

    stem = f"{layout['layout_id']}_{load_case['load_id']}_mesh20_setup"
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    meta_path = out_dir / f"{stem}_meta.json"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "layout_id": layout["layout_id"],
        "load_id": load_case["load_id"],
        "job_dir": str(job_dir),
        "mesh_size_mm": float(model_meta["mesh_size_mm"]),
        "shell_grid": [int(model_meta["nx"]), int(model_meta["ny"])],
        "n_elements": int(model_meta["n_elements"]),
        "n_nodes": int(model_meta["n_nodes"]),
        "board_span_mm": [span_x_mm, span_y_mm],
        "hotspot_mm": [float(response["hotspot_x_mm"]), float(response["hotspot_y_mm"])],
        "sigma_interface_max_mpa": float(response["sigma_interface_max_mpa"]),
        "png": str(png_path),
        "svg": str(svg_path),
        "note": (
            "Current Abaqus shell mesh uses the square board-span envelope derived from layout coordinates. "
            "The dashed irregular outline is the actual FPC mask used elsewhere in the pipeline."
        ),
    }
    meta_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {png_path}")
    print(f"Wrote {svg_path}")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
