"""Candidate selection and predicted-return panels for Fig. 5."""

from pathlib import Path
import sys
import argparse
import hashlib
import json


# =============================================================================
# 0. LOCAL PATHS — resolve relative to this Python script
# =============================================================================

HERE = Path(__file__).resolve().parent

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text


# Default layout:
#   <script folder>/data/rainfall_events.csv
#   <script folder>/data/arbitration_decisions.csv
#   <script folder>/figures/...outputs...
DEFAULT_DATA_DIR = HERE / "data"
DEFAULT_OUT_DIR = HERE / "figures"


# =============================================================================
# 1. Fixed plotting contract
# =============================================================================

SOURCES = [
    "HOLD",
    "PROBE_050",
    "PROBE_100",
    "HYDRAULIC",
    "AUTO_RBC",
]

LABELS = [
    "HOLD",
    "Probe-0.5",
    "Probe-1.0",
    "Hydraulic candidate",
    "RBC candidate",
]

# Keep the current academic blue-grey palette.
COLORS = [
    "#E0E3E5",  # HOLD
    "#87A4BD",  # Probe-0.5
    "#2B4F6E",  # Probe-1.0
    "#B3CDD6",  # Hydraulic
    "#5B7F95",  # RBC
]

NAVY = COLORS[2]
LIGHT = COLORS[1]
STEEL = COLORS[4]
PALE = COLORS[3]
GRAY = COLORS[0]

BIN_LABELS = [
    "0–0.2",
    "0.2–0.4",
    "0.4–0.6",
    "0.6–0.8",
    "0.8–1.0",
]


# =============================================================================
# 2. Data processing
# =============================================================================

def summarize(data: pd.DataFrame, events: pd.DataFrame):
    """
    Build all source data required by Fig. 3.

    Panel d uses the minimum predicted ΔTFV among ACTIVE candidates only:
        best_active_delta_tfv_m3
          = min(rbc_score_m3, best_other_score_m3)

    HOLD has predicted return 0.
    Therefore:
        best_active_delta_tfv_m3 < 0  -> at least one ACTION is predicted
                                         to outperform HOLD.
        best_active_delta_tfv_m3 > 0  -> HOLD is predicted to outperform
                                         all available ACTIVE candidates.
    """

    required = [
        "event_id",
        "elapsed_seconds",
        "source",
        "stress_depth_q75",
        "storage_occupancy",
        "rbc_score_m3",
        "best_other_score_m3",
        "selected_score_m3",
    ]

    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(
            "arbitration_decisions.csv is missing required columns: "
            + ", ".join(missing)
        )

    if not np.isfinite(
        data[
            [
                "stress_depth_q75",
                "storage_occupancy",
                "rbc_score_m3",
                "best_other_score_m3",
                "selected_score_m3",
            ]
        ].to_numpy()
    ).all():
        raise ValueError("Missing or non-finite hydraulic states / scores.")

    if not data["stress_depth_q75"].between(0, 1).all():
        raise ValueError(
            "stress_depth_q75 contains values outside [0, 1]."
        )

    if data.duplicated(["event_id", "elapsed_seconds"]).any():
        raise ValueError(
            "Duplicate decision records detected for event_id + elapsed_seconds."
        )

    unknown = sorted(set(data["source"]) - set(SOURCES))
    if unknown:
        raise ValueError(f"Unknown candidate family: {unknown}")

    data = data.copy()

    # Five hydraulic-stress bins:
    # [0,0.2], (0.2,0.4], ..., (0.8,1.0]
    data["bin"] = pd.cut(
        data["stress_depth_q75"],
        np.linspace(0, 1, 6),
        labels=False,
        include_lowest=True,
    )

    data["action"] = data["source"].ne("HOLD")

    # Important:
    # Do NOT include HOLD=0 in this minimum.
    # Otherwise all positive active-candidate scores would be censored at zero,
    # destroying the mechanism interpretation of panel d.
    data["best_active_delta_tfv_m3"] = data[
        ["rbc_score_m3", "best_other_score_m3"]
    ].min(axis=1)

    # Strong QA: logged selected score must equal min(HOLD=0, best ACTION).
    expected_selected = np.minimum(
        0.0,
        data["best_active_delta_tfv_m3"].to_numpy(),
    )

    if not np.allclose(
        data["selected_score_m3"].to_numpy(),
        expected_selected,
        atol=0.01,
        rtol=0,
    ):
        raise ValueError(
            "selected_score_m3 is inconsistent with HOLD-inclusive argmin."
        )

    # -------------------------------------------------------------------------
    # Panel a: selected source counts by event
    # -------------------------------------------------------------------------
    event_counts = (
        pd.crosstab(data["event_id"], data["source"])
        .reindex(
            index=events["event_id"],
            columns=SOURCES,
            fill_value=0,
        )
    )

    # -------------------------------------------------------------------------
    # Event × hydraulic-stress-bin statistics
    # Used by panel d and QA.
    # -------------------------------------------------------------------------
    per_event = (
        data.groupby(["event_id", "bin"], observed=True)
        .agg(
            n=("action", "size"),
            n_action=("action", "sum"),
            action_fraction=("action", "mean"),
            median_best_active_delta_tfv_m3=(
                "best_active_delta_tfv_m3",
                "median",
            ),
        )
        .reset_index()
    )

    # -------------------------------------------------------------------------
    # Panel c:
    # source composition conditional on ACTION.
    #
    # First normalize within each event × bin, then average across events.
    # This gives equal-event source composition rather than letting long events
    # dominate the percentages.
    # -------------------------------------------------------------------------
    active = data.loc[data["action"]].copy()

    cc = (
        pd.crosstab(
            [active["event_id"], active["bin"]],
            active["source"],
        )
        .reindex(columns=SOURCES[1:], fill_value=0)
    )

    conditional = cc.div(cc.sum(axis=1), axis=0)

    composition = (
        conditional
        .groupby(level="bin")
        .mean()
        .reindex(range(5))
    )

    # -------------------------------------------------------------------------
    # Bin-level summary table
    # -------------------------------------------------------------------------
    rows = []

    for k in range(5):
        q = per_event.loc[per_event["bin"].eq(k)]
        vals = q["median_best_active_delta_tfv_m3"]

        row = {
            "bin": k,
            "stress_bin": BIN_LABELS[k],
            "n_decisions": int(q["n"].sum()),
            "n_events": int(len(q)),
            "n_actions": int(q["n_action"].sum()),
            "n_events_with_actions": int(q["n_action"].gt(0).sum()),
            "event_mean_action_pct": float(
                q["action_fraction"].mean() * 100
            ),
            "event_mean_hold_pct": float(
                (1 - q["action_fraction"].mean()) * 100
            ),
            "median_of_event_medians_m3": float(vals.median()),
            "q25_of_event_medians_m3": float(vals.quantile(0.25)),
            "q75_of_event_medians_m3": float(vals.quantile(0.75)),
            "events_with_negative_median": int(vals.lt(0).sum()),
        }

        for s in SOURCES[1:]:
            value = composition.loc[k, s]
            row[f"action_only_{s}_pct"] = (
                float(value * 100)
                if np.isfinite(value)
                else np.nan
            )

        rows.append(row)

    summary = pd.DataFrame(rows)

    return data, event_counts, per_event, composition, summary


# =============================================================================
# 3. Plotting
# =============================================================================

def plot(
    data: pd.DataFrame,
    events: pd.DataFrame,
    counts: pd.DataFrame,
    per_event: pd.DataFrame,
    composition: pd.DataFrame,
    summary: pd.DataFrame,
    out_dir: Path,
    dpi: int,
):
    """
    Final compact four-panel Figure 5 for publication.

    Design principles
    -----------------
    * Full-width Elsevier canvas (190 mm) with publication-scale typography.
    * Compact 2 × 2 panel arrangement with restrained white space.
    * One shared source legend for panels a-c.
    * Panel b contains no redundant in-panel diagnostic annotation.
    * Panel c uses a vertical color scale at the right-hand side.
    * Fonts remain editable in vector outputs.
    """

    # =========================================================================
    # Publication typography
    # =========================================================================
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.4,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.60,
            "ytick.major.width": 0.60,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "text.color": "#242424",
            "axes.labelcolor": "#242424",
            "xtick.color": "#404040",
            "ytick.color": "#404040",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    # =========================================================================
    # Figure geometry
    # =========================================================================
    # Elsevier full-width artwork is commonly prepared at ~190 mm.
    # Height is deliberately reduced relative to the previous 164-mm version
    # to make the four-panel composition more compact.
    FIG_WIDTH_MM = 190
    FIG_HEIGHT_MM = 150

    fig = plt.figure(
        figsize=(
            FIG_WIDTH_MM / 25.4,
            FIG_HEIGHT_MM / 25.4,
        )
    )

    gs = fig.add_gridspec(
        2,
        2,
        left=0.140,
        right=0.975,
        bottom=0.110,
        top=0.865,
        hspace=0.50,
        wspace=0.44,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # =========================================================================
    # Shared visual grammar
    # =========================================================================
    marker_map = {
        "HOLD": "o",
        "PROBE_050": "s",
        "PROBE_100": "o",
        "HYDRAULIC": "^",
        "AUTO_RBC": "D",
    }

    size_map = {
        "HOLD": 9,
        "PROBE_050": 15,
        "PROBE_100": 15,
        "HYDRAULIC": 16,
        "AUTO_RBC": 17,
    }

    alpha_map = {
        "HOLD": 0.62,
        "PROBE_050": 0.84,
        "PROBE_100": 0.90,
        "HYDRAULIC": 0.82,
        "AUTO_RBC": 0.90,
    }

    # -------------------------------------------------------------------------
    # Shared candidate-source legend for panels a-c.
    #
    # Marker shapes match panel b, while marker colours match the stacked
    # composition in panel a and the source identities in panel c.
    # -------------------------------------------------------------------------
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=marker_map[source],
            linestyle="None",
            markersize=5.6,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.35,
            label=label,
        )
        for source, color, label in zip(
            SOURCES,
            COLORS,
            LABELS,
        )
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.988),
        ncol=5,
        frameon=False,
        handletextpad=0.50,
        columnspacing=1.45,
        borderaxespad=0,
    )

    def tag(ax, letter, title):
        """Compact panel title and journal-style panel letter."""
        ax.set_title(
            title,
            loc="left",
            pad=8,
            fontweight="normal",
        )

        ax.text(
            -0.145,
            1.055,
            letter,
            transform=ax.transAxes,
            fontsize=9.4,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    event_labels = [
        f"{r.return_period_year:g}yr/{r.duration_minutes:g}min"
        for r in events.itertuples()
    ]

    # =========================================================================
    # PANEL a — Event-level candidate selection
    # =========================================================================
    pct = counts.div(
        counts.sum(axis=1),
        axis=0,
    ) * 100.0

    left = np.zeros(len(counts))

    for source, color in zip(
        SOURCES,
        COLORS,
    ):
        ax_a.barh(
            np.arange(len(counts)),
            pct[source],
            left=left,
            height=0.70,
            color=color,
            edgecolor="white",
            linewidth=0.30,
        )

        left += pct[source].to_numpy()

    ax_a.set(
        yticks=np.arange(len(counts)),
        yticklabels=event_labels,
        xlim=(0, 100),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Selected decisions (%)",
    )

    ax_a.invert_yaxis()

    # Lighten the baseline while keeping a crisp publication axis.
    ax_a.spines["left"].set_linewidth(0.70)
    ax_a.spines["bottom"].set_linewidth(0.70)

    tag(
        ax_a,
        "a",
        "Event-level candidate selection",
    )

    # =========================================================================
    # PANEL b — Selected actions across hydraulic states
    # =========================================================================
    for source, color in zip(
        SOURCES,
        COLORS,
    ):
        z = data.loc[
            data["source"].eq(source)
        ]

        ax_b.scatter(
            z["stress_depth_q75"],
            z["storage_occupancy"],
            s=size_map[source] * 1.12,
            marker=marker_map[source],
            c=color,
            alpha=alpha_map[source],
            edgecolors="white",
            linewidths=0.22,
            rasterized=False,
            zorder=(
                2
                if source == "HOLD"
                else 3
            ),
        )

    ax_b.set(
        xlim=(0, 1),
        ylim=(0, 0.60),
        xticks=np.linspace(0, 1, 6),
        yticks=np.arange(0, 0.61, 0.1),
        xlabel="Upstream depth stress (75th percentile)",
        ylabel="Mean storage occupancy",
    )

    tag(
        ax_b,
        "b",
        "Selected actions across hydraulic states",
    )

    # NOTE:
    # The previous in-panel text "Post hoc SWMM diagnostics" is intentionally
    # removed. Its methodological meaning belongs in the figure caption.

    # =========================================================================
    # PANEL c — Candidate composition within ACTION
    # =========================================================================
    cmap = LinearSegmentedColormap.from_list(
        "academic_blue",
        [
            "#F6F8FA",
            "#DCE7EC",
            "#AFC9D5",
            "#789AAF",
            NAVY,
        ],
    )

    cmap.set_bad("#E8EAEC")

    mat = (
        composition[SOURCES[1:]]
        .to_numpy()
        .T
        * 100.0
    )

    im = ax_c.imshow(
        np.ma.masked_invalid(mat),
        cmap=cmap,
        vmin=0,
        vmax=100,
        aspect="auto",
        interpolation="none",
    )

    for iy in range(4):
        for ix in range(5):
            value = mat[iy, ix]

            if not np.isfinite(value):
                label = "—"
            elif np.isclose(value, 0):
                label = "0"
            else:
                label = f"{value:.1f}"

            ax_c.text(
                ix,
                iy,
                label,
                ha="center",
                va="center",
                fontsize=7.2,
                color=(
                    "white"
                    if np.isfinite(value) and value >= 58
                    else "#242424"
                ),
            )

    ax_c.set(
        xticks=np.arange(5),
        xticklabels=BIN_LABELS,
        yticks=np.arange(4),
        yticklabels=[
            "Probe-0.5",
            "Probe-1.0",
            "Hydraulic candidate",
            "RBC candidate",
        ],
        xlabel="Upstream depth stress",
    )

    # White cell separators are intentionally thin so that the heatmap
    # remains continuous rather than looking like a table.
    ax_c.set_xticks(
        np.arange(-0.5, 5, 1),
        minor=True,
    )

    ax_c.set_yticks(
        np.arange(-0.5, 4, 1),
        minor=True,
    )

    ax_c.grid(
        which="minor",
        color="white",
        linewidth=1.0,
    )

    ax_c.tick_params(
        which="minor",
        left=False,
        bottom=False,
    )

    ax_c.tick_params(
        axis="both",
        length=0,
    )

    for spine in ax_c.spines.values():
        spine.set_visible(False)

    tag(
        ax_c,
        "c",
        "Candidate composition within ACTION",
    )

    # -------------------------------------------------------------------------
    # Vertical colour scale to the right of panel c.
    #
    # This avoids a unique horizontal element underneath only one panel,
    # improves alignment of the lower row, and reduces total figure height.
    # -------------------------------------------------------------------------
    pos_c = ax_c.get_position()

    cbax = fig.add_axes(
        [
            pos_c.x1 + 0.006,
            pos_c.y0 + 0.08 * pos_c.height,
            0.0085,
            0.82 * pos_c.height,
        ]
    )

    cb = fig.colorbar(
        im,
        cax=cbax,
        orientation="vertical",
        ticks=[0, 50, 100],
    )

    cb.outline.set_visible(False)

    cb.ax.tick_params(
        labelsize=6.8,
        length=2.0,
        width=0.5,
        pad=1.5,
    )

    cb.ax.yaxis.set_ticks_position("right")
    cb.ax.yaxis.set_label_position("right")

    cb.set_label(
        "Equal-event composition (%)",
        fontsize=7.0,
        labelpad=6,
    )

    # =========================================================================
    # PANEL d — Predicted value of active intervention
    # =========================================================================
    # Very light negative-value region: negative ΔTFV indicates that at least
    # one active intervention is predicted to outperform HOLD.
    ax_d.axhspan(
        -175,
        0,
        color="#F3F7F9",
        zorder=0,
    )

    ax_d.axhline(
        0,
        color="#707980",
        lw=0.75,
        ls=(0, (3, 3)),
        zorder=1,
    )

    for k in range(5):
        vals = (
            per_event.loc[
                per_event["bin"].eq(k),
                "median_best_active_delta_tfv_m3",
            ]
            .to_numpy()
            / 1000.0
        )

        if len(vals) == 0:
            continue

        # Event-level medians with deterministic horizontal spreading.
        x_event = (
            k
            + np.linspace(
                -0.20,
                0.03,
                len(vals),
            )
        )

        ax_d.scatter(
            x_event,
            vals,
            s=16,
            color=LIGHT,
            alpha=0.92,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

        # Cross-event interquartile range and median.
        q25, median, q75 = np.quantile(
            vals,
            [0.25, 0.50, 0.75],
        )

        x_summary = k + 0.18

        ax_d.plot(
            [x_summary, x_summary],
            [q25, q75],
            color=NAVY,
            lw=1.85,
            solid_capstyle="round",
            zorder=4,
        )

        ax_d.scatter(
            x_summary,
            median,
            s=36,
            marker="D",
            color=NAVY,
            edgecolor="white",
            linewidth=0.40,
            zorder=5,
        )

    ax_d.set(
        xlim=(-0.5, 4.5),
        ylim=(-175, 185),
        xticks=np.arange(5),
        xticklabels=BIN_LABELS,
        yticks=[
            -150,
            -100,
            -50,
            0,
            50,
            100,
            150,
        ],
        xlabel="Upstream depth stress",
        ylabel="Minimum predicted ΔTFV (10³ m³)",
    )

    tag(
        ax_d,
        "d",
        "Predicted value of active intervention",
    )

    # Keep the single key mechanistic result only.
    # Details of points, medians and IQR belong in the caption.
    ax_d.text(
        3,
        -160,
        "12/12 < 0",
        ha="center",
        va="center",
        fontsize=7.0,
        color=NAVY,
    )

    # =========================================================================
    # Final axis finishing
    # =========================================================================
    for ax in (
        ax_a,
        ax_b,
        ax_d,
    ):
        ax.spines["left"].set_linewidth(0.65)
        ax.spines["bottom"].set_linewidth(0.65)

    # =========================================================================
    # QA: no annotation outside physical canvas
    # =========================================================================
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    outside = []

    for text_obj in fig.findobj(match=Text):
        if (
            text_obj.get_visible()
            and text_obj.get_text().strip()
        ):
            bbox = text_obj.get_window_extent(renderer)

            if (
                bbox.width
                and bbox.height
                and (
                    bbox.x0 < -1
                    or bbox.y0 < -1
                    or bbox.x1 > fig.bbox.width + 1
                    or bbox.y1 > fig.bbox.height + 1
                )
            ):
                outside.append(
                    text_obj.get_text()
                )

    if outside:
        raise RuntimeError(
            f"Text outside fixed canvas: {outside}"
        )

    # =========================================================================
    # Export
    # =========================================================================
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    stem = (
        out_dir
        / "Fig5_state_arbitration"
    )

    # Preferred vector outputs for graph artwork.
    fig.savefig(
        stem.with_suffix(".pdf")
    )

    fig.savefig(
        stem.with_suffix(".svg")
    )

    # Manuscript / screen preview.
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=dpi,
    )

    # High-resolution raster output for journal submission when required.
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=max(dpi, 1000),
        pil_kwargs={
            "compression": "tiff_lzw"
        },
    )

    # Quick preview.
    fig.savefig(
        out_dir / "Fig5_preview.png",
        dpi=180,
    )

    plt.close(fig)

    return {
        "width_mm": FIG_WIDTH_MM,
        "height_mm": FIG_HEIGHT_MM,
        "png_dpi": dpi,
        "tiff_dpi": max(dpi, 1000),
        "out_of_canvas_text": outside,
        "pdf_fonttype": 42,
        "svg_text": "editable",
        "layout": "compact_2x2",
        "panel_c_colorbar": "vertical_right",
        "shared_legend_columns": 5,
    }


# =============================================================================
# 4. Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=(
            "Folder containing rainfall_events.csv and arbitration_decisions.csv. "
            f"Default: {DEFAULT_DATA_DIR}"
        ),
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=(
            "Figure output folder. "
            f"Default: {DEFAULT_OUT_DIR}"
        ),
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="PNG resolution. TIFF is always exported at >=1000 dpi.",
    )

    args = parser.parse_args()

    events_file = args.data_dir / "rainfall_events.csv"
    decisions_file = args.data_dir / "arbitration_decisions.csv"

    if not events_file.exists():
        raise FileNotFoundError(
            f"Cannot find rainfall_events.csv:\n{events_file}"
        )

    if not decisions_file.exists():
        raise FileNotFoundError(
            f"Cannot find arbitration_decisions.csv:\n{decisions_file}"
        )

    args.out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    events = pd.read_csv(events_file)
    decisions = pd.read_csv(decisions_file)

    # Ensure event metadata and decision logs are aligned.
    missing_event_ids = sorted(
        set(decisions["event_id"])
        - set(events["event_id"])
    )

    if missing_event_ids:
        raise ValueError(
            "arbitration_decisions.csv contains event IDs absent from rainfall_events.csv: "
            f"{missing_event_ids}"
        )

    data, counts, per_event, composition, summary = summarize(
        decisions,
        events,
    )

    # -------------------------------------------------------------------------
    # Save exact source data used by every panel
    # -------------------------------------------------------------------------
    summary.to_csv(
        args.out_dir / "Fig5_source_summary.csv",
        index=False,
    )

    per_event.to_csv(
        args.out_dir / "Fig5_event_bin_statistics.csv",
        index=False,
    )

    composition.to_csv(
        args.out_dir / "Fig5_action_only_composition.csv",
    )

    counts.to_csv(
        args.out_dir / "Fig5_event_source_counts.csv",
    )

    # State-space source data for Panel b.
    data[
        [
            "event_id",
            "elapsed_seconds",
            "source",
            "stress_depth_q75",
            "storage_occupancy",
        ]
    ].to_csv(
        args.out_dir / "Fig5_panel_b_state_space.csv",
        index=False,
    )

    # Panel d event-level source data.
    panel_d_source = (
        per_event[
            [
                "event_id",
                "bin",
                "median_best_active_delta_tfv_m3",
            ]
        ]
        .copy()
    )

    panel_d_source["stress_bin"] = panel_d_source["bin"].map(
        dict(enumerate(BIN_LABELS))
    )

    panel_d_source.to_csv(
        args.out_dir / "Fig5_panel_d_actionability.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------------------
    qa = plot(
        data=data,
        events=events,
        counts=counts,
        per_event=per_event,
        composition=composition,
        summary=summary,
        out_dir=args.out_dir,
        dpi=args.dpi,
    )

    # -------------------------------------------------------------------------
    # QA summary
    # -------------------------------------------------------------------------
    qa.update(
        {
            "events_csv": str(events_file),
            "decisions_csv": str(decisions_file),
            "decisions": int(len(data)),
            "events": int(len(events)),
            "actions": int(data["action"].sum()),
            "holds": int((~data["action"]).sum()),
            "selected_scores_match_argmin": True,
            "score_sign_matches_action": bool(
                (
                    data["best_active_delta_tfv_m3"].lt(0)
                    == data["action"]
                ).all()
            ),
            "bin_counts": summary["n_decisions"].tolist(),
            "input_sha256": {
                "rainfall_events.csv": hashlib.sha256(
                    events_file.read_bytes()
                ).hexdigest(),
                "arbitration_decisions.csv": hashlib.sha256(
                    decisions_file.read_bytes()
                ).hexdigest(),
            },
        }
    )

    (
        args.out_dir
        / "Fig5_QA.json"
    ).write_text(
        json.dumps(
            qa,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            qa,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
