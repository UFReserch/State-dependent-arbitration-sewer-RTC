"""Temporal flood response and storage–conveyance utilization for Fig. 7."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent

# Use the scientific packages installed in the ACTIVE Python environment.
# Do not prepend the historical _plot_deps bundle: in the local project that
# bundle may contain binary extensions compiled for another Python minor
# version and can shadow the environment's compatible NumPy installation.
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

NAVY = "#2B4F6E"
STEEL = "#5B7F95"
PALE = "#B3CDD6"
LIGHT = "#87A4BD"


def build(data,out,dpi):
    events=pd.read_csv(data/"rainfall_events.csv")
    t=pd.read_csv(data/"aligned_hydraulic_response.csv")
    m=pd.read_csv(data/"storage_utilization.csv").set_index("event_id").loc[events.event_id]
    q=pd.read_csv(data/"conveyance_utilization.csv")
    ids=events.event_id.tolist()
    if t.duplicated(["event_id","elapsed_seconds"]).any():raise ValueError("Duplicate time rows.")
    grid=np.arange(-120,241,5)
    rates=[];heads=[]
    for ev in ids:
        raw=t[t.event_id.eq(ev)]
        expected_peak=int(raw.loc[raw.rbc_rate_m3s.idxmax(), "elapsed_seconds"])
        if expected_peak != int(m.loc[ev,"reference_peak_seconds"]):
            raise ValueError("Time reference is not the Auto-RBC flooding peak.")
        if not np.allclose(raw.relative_peak_min,(raw.elapsed_seconds-expected_peak)/60):
            raise ValueError("Input curves have not been aligned to the Auto-RBC peak.")
        z=raw.set_index("relative_peak_min").sort_index()
        if not np.isin(grid,z.index).all():raise ValueError("Common window requires missing samples.")
        if not np.allclose(np.diff(z.elapsed_seconds),300):raise ValueError("Unexpected output grid.")
        # Exact common 300-s samples; no interpolation, smoothing or extrapolation.
        rates.append(z.loc[grid,"flood_rate_relief_pct"].to_numpy())
        heads.append(z.loc[grid,"additional_storage_m3"].to_numpy()/1000)
        if not np.isclose(z.loc[0,"additional_storage_m3"],
                          m.loc[ev,"available_storage_difference_at_reference_peak_m3"],atol=1e-6):
            raise ValueError("Reference-peak storage mismatch.")
    rates=np.array(rates);heads=np.array(heads)
    flow=q[(q.scope=="supervised82")&(q.threshold_basis=="per_channel")]
    quant=np.sort(flow["quantile"].unique())
    matrix=flow.pivot(index="event_id",columns="quantile",values="difference_mean_count").loc[ids,quant]
    if matrix.isna().any().any():raise ValueError("Incomplete flow threshold matrix.")

    # ---------------------------------------------------------------------
    # Water Research / Elsevier publication typography
    # ---------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.1,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.6,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": .70,
        "xtick.major.width": .65,
        "ytick.major.width": .65,
        "xtick.major.size": 3.1,
        "ytick.major.size": 3.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#242424",
        "axes.labelcolor": "#242424",
        "xtick.color": "#303030",
        "ytick.color": "#303030",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    FIG_WIDTH_MM = 190
    FIG_HEIGHT_MM = 150

    fig = plt.figure(
        figsize=(FIG_WIDTH_MM / 25.4, FIG_HEIGHT_MM / 25.4)
    )

    gs = fig.add_gridspec(
        2,
        2,
        left=.135,
        right=.975,
        bottom=.115,
        top=.855,
        hspace=.50,
        wspace=.40,
    )

    a, b, c, d = [
        fig.add_subplot(gs[i, j])
        for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]
    ]

    def tag(ax, letter, title):
        """
        Draw panel letter and panel title on the same fixed baseline.

        Using explicit axes-fraction text instead of ax.set_title() makes all
        four panel headings horizontally and vertically aligned regardless of
        local legends or axis-label lengths.
        """
        y = 1.060

        ax.text(
            -0.115,
            y,
            letter,
            transform=ax.transAxes,
            fontsize=9.6,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False,
        )

        ax.text(
            0.000,
            y,
            title,
            transform=ax.transAxes,
            fontsize=8.6,
            fontweight="normal",
            ha="left",
            va="bottom",
            color="#242424",
            clip_on=False,
        )
    def band(ax,arr):
        for row in arr: ax.plot(grid,row,color="#B8C8D1",lw=.60,alpha=.70,zorder=1)
        lo,med,hi=np.quantile(arr,[.25,.5,.75],axis=0)
        ax.fill_between(grid,lo,hi,color=PALE,alpha=.65,zorder=2)
        ax.plot(grid,med,color=NAVY,lw=1.60,zorder=3)
        ax.axhline(0,color="#7D878F",lw=.7,ls=(0,(3,3)),zorder=0)
        ax.axvline(0,color="#7D878F",lw=.7,ls=(0,(3,3)),zorder=0)
        ax.set(xlim=(-120,240),xticks=[-120,0,120,240],xlabel="Time relative to Auto-RBC flooding peak (min)")
        ax.margins(y=.12)
    band(a,rates);band(b,heads)
    a.set_ylabel("Flooding-rate reduction\n(% of Auto-RBC peak rate)")
    b.set_ylabel("Additional available storage\n(10³ m³)")
    tag(a, "a", "Time-resolved flooding response")
    tag(b, "b", "Storage availability around the flooding peak")
    fig.legend(
        handles=[
            Line2D([], [], color=NAVY, lw=1.6, label="Event median"),
            Patch(facecolor=PALE, label="Event IQR"),
            Line2D([], [], color="#B8C8D1", lw=.8, label="Individual event"),
        ],
        loc="upper center",
        bbox_to_anchor=(.535, .982),
        ncol=3,
        frameon=False,
        handlelength=2.2,
        handletextpad=.55,
        columnspacing=1.55,
        borderaxespad=0,
        fontsize=7.7,
    )
    # Reference-peak event counts are retained in Fig7_QA.json and the
    # manuscript text rather than repeated inside Panel b.

    yp=m.proposed_mean_high90_minutes.to_numpy();yr=m.rbc_mean_high90_minutes.to_numpy()
    for k in range(len(ids)):
        c.plot([yp[k],yr[k]],[k,k],color=PALE,lw=1.70,zorder=1)
    c.scatter(yr,range(len(ids)),s=24,color=STEEL,marker="s",edgecolors="white",lw=.35,zorder=2)
    c.scatter(yp,range(len(ids)),s=28,color=NAVY,marker="o",edgecolors="white",lw=.35,zorder=3)
    elabels=[f"{r.return_period_year:g}yr/{r.duration_minutes:g}min" for r in events.itertuples()]
    c.set(xlim=(0,75),xticks=[0,25,50,75],ylim=(len(ids)-.5,-.5),
          yticks=range(len(ids)),yticklabels=elabels,
          xlabel="Mean duration of ≥90% storage occupancy (min)")
    c.tick_params(axis="y", length=0, labelsize=7.2, pad=3.8)
    tag(c, "c", "Duration of high storage occupancy")
    c.legend(
        handles=[
            Line2D(
                [], [],
                ls="",
                marker="o",
                color=NAVY,
                label="Proposed RTC",
                markersize=5.3,
            ),
            Line2D(
                [], [],
                ls="",
                marker="s",
                color=STEEL,
                label="Auto-RBC",
                markersize=5.1,
            ),
        ],
        loc="upper right",
        bbox_to_anchor=(.985, .975),
        ncol=1,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#D6DEE3",
        framealpha=.94,
        handletextpad=.45,
        labelspacing=.35,
        borderpad=.35,
        borderaxespad=0,
        fontsize=7.1,
    )

    for k,qv in enumerate(quant):
        values=matrix[qv].to_numpy()
        yy=k+np.linspace(-.18,.02,len(values))
        d.scatter(values,yy,s=13,color=LIGHT,edgecolors="white",lw=.35,zorder=2)
        low,med,high=np.quantile(values,[.25,.5,.75])
        d.plot([low,high],[k+.23,k+.23],color=NAVY,lw=2.0,zorder=3)
        d.scatter(med,k+.23,s=30,marker="D",color=NAVY,edgecolors="white",lw=.35,zorder=4)
    d.axvline(0,color="#7D878F",lw=.7,ls=(0,(3,3)),zorder=0)
    d.set(xlim=(-3.2,12.2),xticks=[-3,0,3,6,9,12],ylim=(len(quant)-.45,-.55),
          yticks=range(len(quant)),yticklabels=[f"{v*100:g}" for v in quant],
          xlabel="Difference in mean high-flow channel count",
          ylabel="Channel-specific flow-threshold percentile (%)")
    d.tick_params(axis="y", length=0, labelsize=7.4, pad=3.8)
    tag(d, "d", "Flow-threshold sensitivity")
    # The 82-channel analysis scope and event-summary definition are
    # documented in the figure caption / source data rather than inside Panel d.
    # Fixed-size final canvas: detect accidental out-of-bounds annotations.
    fig.canvas.draw();renderer=fig.canvas.get_renderer();outside=[]
    for text in fig.findobj(match=Text):
        if text.get_visible() and text.get_text().strip():
            box=text.get_window_extent(renderer)
            if box.width and box.height and (box.x0< -1 or box.y0< -1 or
                  box.x1>fig.bbox.width+1 or box.y1>fig.bbox.height+1):
                outside.append(text.get_text())
    if outside:raise RuntimeError(f"Labels outside canvas: {outside}")
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"Fig7_temporal_storage.{ext}", dpi=dpi)

    fig.savefig(
        out / "Fig7_temporal_storage.tiff",
        dpi=max(dpi, 1000),
        pil_kwargs={"compression": "tiff_lzw"},
    )

    fig.savefig(out / "Fig7_preview.png", dpi=180)
    plt.close(fig)
    summaries=[]
    for name,arr in [("flood_rate_relief_pct",rates),("additional_storage_1000m3",heads)]:
        low,med,high=np.quantile(arr,[.25,.5,.75],axis=0)
        for j,time in enumerate(grid):
            summaries.append({"quantity":name,"relative_peak_min":int(time),
                              "event_q25":low[j],"event_median":med[j],"event_q75":high[j]})
    pd.DataFrame(summaries).to_csv(out/"Fig7_temporal_summary.csv",index=False)
    fs=matrix.quantile([.25,.5,.75]).T.rename(columns={.25:"q25",.5:"median",.75:"q75"})
    fs["positive_events"]=(matrix>0).sum(axis=0);fs["negative_events"]=(matrix<0).sum(axis=0)
    fs.to_csv(out/"Fig7_flow_summary.csv")
    m.to_csv(out/"Fig7_event_source_data.csv")
    delta=yr-yp;head=m.available_storage_difference_at_reference_peak_m3
    result={"events":len(ids),"out_of_canvas_text":outside,
            "flow_scope":"82 supervised channels; system/event aggregates only"}
    (out/"Fig7_QA.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=HERE/"data")
    p.add_argument("--out-dir",type=Path,default=HERE/"figures")
    p.add_argument("--dpi",type=int,default=600)
    a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
    build(a.data_dir,a.out_dir,a.dpi)


if __name__=="__main__":main()
