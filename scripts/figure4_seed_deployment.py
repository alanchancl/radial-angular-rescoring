"""LANL Figure 4: audit the five-seed cohort and plot its discrete gamma response."""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "outputs"
SOURCE = ROOT / "geometry_followup_v1"
OUT = ROOT / "figure4_seed_deployment_n5"
GAMMAS = [0, .25, .5, 1, 2, 4, 8]
METHODS = ["radial", "g0.25", "g0.5", "g1", "g2", "g4", "g8"]
SEEDS = list(range(101, 106))
COHORTS = [("development", "sage_gru"), ("development", "evolvegcn_o"),
           ("temporal_transfer", "argus_ip"), ("temporal", "argus_ip")]


def audit():
    rows, populations = [], {}
    index = pd.read_csv(SOURCE / "expanded/per_model.csv").set_index(
        ["dataset", "family", "seed", "method"])
    assert index.index.is_unique
    for dataset, family in COHORTS:
        period = "development" if dataset == "development" else "second"
        for seed in SEEDS:
            run = f"{family}_{seed}"
            folder = SOURCE / "analysis" / dataset / run
            meta = json.loads((SOURCE / "cache" / dataset / run / "complete.json").read_text())
            ck = Path(meta["checkpoint"])
            assert hashlib.sha256(ck.read_bytes()).hexdigest() == meta["checkpoint_sha256"]
            if dataset == "temporal_transfer":
                dev = json.loads((SOURCE / "cache/development" / run / "complete.json").read_text())
                assert meta["fixed_development_weights"] and meta["training_updates"] == 0
                assert meta["checkpoint_sha256"] == dev["checkpoint_sha256"]
                assert meta["carry_state_from"] == "Development test end at864000"
            if dataset == "temporal":
                assert "temporal" in ck.parts
            windows = pd.read_csv(folder / "windows.csv")
            for method in [*METHODS, "ip"]:
                w = windows.loc[windows.method == method].sort_values("hour")
                assert w.hour.is_unique and (w.alerts == 50).all() and len(w) == 199
                assert (w.detected_events <= w.red_events).all()
                population = w[["hour", "candidates", "red_events", "red_pairs"]].to_numpy()
                np.testing.assert_array_equal(populations.setdefault(period, population), population)
                hits, total = int(w.detected_events.sum()), int(w.red_events.sum())
                ref = index.loc[dataset, family, seed, method]
                assert ref.epoch == meta["epoch"] and ref.detected_events == hits
                assert total == ref.positive_events == (316 if period == "development" else 333)
                assert np.isclose(ref.event_recall, hits / total, rtol=0, atol=1e-14)
                rows.append(dict(dataset=dataset, family=family, seed=seed, epoch=meta["epoch"],
                                 method=method, hits=hits, positive_events=total,
                                 recall_pct=100 * hits / total, checkpoint_sha256=meta["checkpoint_sha256"]))
    return pd.DataFrame(rows)


def plot(data, single_row=False):
    plt.rcParams.update({"font.family":"serif", "font.serif":["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset":"stix", "font.size":8.6, "pdf.fonttype":42,
                         "svg.fonttype":"none", "axes.unicode_minus":False})
    if single_row:
        fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.95),
                                 gridspec_kw=dict(width_ratios=[1, 1, 1.24], left=.074,
                                                  right=.986, bottom=.225, top=.765, wspace=.22))
    else:
        fig = plt.figure(figsize=(7.15, 5.52))
        gs = fig.add_gridspec(2, 2, left=.092, right=.979, top=.895, bottom=.095,
                              hspace=.39, wspace=.18, height_ratios=[1, 1.04])
        axes = [fig.add_subplot(gs[0,0]), fig.add_subplot(gs[0,1]), fig.add_subplot(gs[1,:])]
    x = np.arange(len(GAMMAS))
    ink = "#22313b"
    colors = ["#244e83", "#1f827c", "#65788b", "#ac5422", "#923766"]
    styles = ["-", (0,(4,2)), (0,(1.6,1.3)), "-", (0,(5,1.7,1.4,1.7))]
    titles = ["(a)  GraphSAGE+GRU (n=5)", "(b)  EvolveGCN-O (n=5)", "(c)  Argus-IP across deployment protocols"]
    if single_row:
        titles[2] = "(c)  Argus-IP across periods"
    summary = []
    for i, ax in enumerate(axes):
        ax.set_title(titles[i], loc="left", fontweight="bold", color=ink, fontsize=9 if single_row else 10, pad=6)
        ax.set(xlim=(-.14,6.14), ylim=(-2,84) if i<2 else (0,85),
               xticks=x, xticklabels=[f"{g:g}" for g in GAMMAS],
               yticks=np.arange(0,81,20))
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce1e5",linewidth=.55)
        ax.axvline(3, color="#747e88", lw=.8, ls=(0,(3,2)), zorder=1.5)
        ax.spines[["top","right"]].set_visible(False)
        for side in ["bottom","left"]:
            ax.spines[side].set_color("#829099")
        ax.tick_params(length=2.6, color="#829099", labelsize=8)
        if not single_row or i==1:
            ax.set_xlabel(r"Rescoring exponent $\gamma$ (discrete grid)",labelpad=3)
        if i==0 or (i==2 and not single_row):
            ax.set_ylabel("Event Recall@50/h (%)")
    for i, (dataset,family) in enumerate(COHORTS):
        ax = axes[min(i,2)]
        tab = data.loc[(data.dataset==dataset)&(data.family==family)].pivot(
            index="seed", columns="method", values="recall_pct").loc[SEEDS,METHODS]
        v = tab.to_numpy()
        if i<2:
            if i==1:
                for sub, col in [(v[:3],colors[0]),(v[3:],colors[3])]:
                    ax.fill_between(x, sub.min(axis=0), sub.max(axis=0),color=col,alpha=.065,lw=0)
            for j, vals in enumerate(v):
                ax.plot(x, vals, color=colors[j], ls=styles[j], lw=1.4)
                peak = vals == vals.max()
                ax.scatter(x[peak], vals[peak], s=23, c=ink, edgecolors="white", lw=.65,zorder=4)
        else:
            avg = v.mean(axis=0)
            sd = v.std(axis=0, ddof=1)
            color = "#245d88" if i==2 else "#b95720"
            name = "Frozen weights + carried state" if i==2 else "Independent retraining"
            ax.fill_between(x,avg-sd,avg+sd,color=color,alpha=.15,lw=0)
            ax.plot(x,avg,color=color,lw=1.8,label=name)
            best = np.argmax(avg)
            ax.scatter(x[best],avg[best],s=36,c=color,edgecolors="white",lw=.8,zorder=4)
            ax.scatter([3],[avg[3]],s=22,facecolor="white",edgecolors=color,lw=1.1,zorder=4)
            labels = [(best,(2,8) if i==2 else (-4,8)),(3,(-15,-12) if i==2 else (16,-11))]
            if single_row:
                labels = [(best,(9,5) if i==2 else (0,-12)),(3,(-12,5) if i==2 else (6,-12))]
            for idx, offset in labels:
                ax.annotate(f"{avg[idx]:.2f}%",(x[idx],avg[idx]),xytext=offset,
                            textcoords="offset points",ha="center",color=color,fontsize=7.5 if single_row else 9.2)
            for j,g in enumerate(GAMMAS):
                summary.append(dict(protocol=dataset,gamma=g,mean_pct=avg[j],sd_pp=sd[j],
                                    lower_mean_minus_sd_pct=avg[j]-sd[j],upper_mean_plus_sd_pct=avg[j]+sd[j],
                                    min_pct=v[:,j].min(),max_pct=v[:,j].max()))
    handles = [Line2D([],[],color=c,ls=ls,lw=1.5,label=(f"Seed {s}" if s==101 else str(s)))
               for c,ls,s in zip(colors,styles,SEEDS)]
    handles += [Line2D([],[],marker="o",linestyle="none",ms=4,color=ink,label="Seed-specific grid maximum"),
                Line2D([],[],ls=(0,(3,2)),lw=.85,color="#747e88",label=r"Default $\gamma=1$")]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.50,.988),ncol=7,
               frameon=False,fontsize=9.1,handlelength=1.5,handletextpad=.4,columnspacing=.85)
    axes[1].text(3.95 if single_row else 4.35,53,"Angular-sensitive" if single_row else "Angular-sensitive seeds",ha="center",va="center",
                 color="#824320",fontsize=8.5)
    axes[1].text(3.95 if single_row else 4.35,13,"Radial-dominant" if single_row else "Radial-dominant seeds",ha="center",va="center",
                 color=colors[0],fontsize=8.5)
    stats = pd.DataFrame(summary)
    peaks = stats.loc[stats.groupby("protocol").mean_pct.idxmax()]
    lower, upper = sorted(peaks.mean_pct)
    bracket_x = .28 if single_row else 1.87
    for peak in peaks.itertuples():
        axes[2].plot([GAMMAS.index(peak.gamma),bracket_x],[peak.mean_pct]*2,
                     color="#5e6871",lw=.7,ls=(0,(2,2)),zorder=2.3)
    axes[2].annotate("",xy=(bracket_x,upper),xytext=(bracket_x,lower),
                     arrowprops=dict(arrowstyle="<->",color=ink,lw=.95,shrinkA=0,shrinkB=0))
    axes[2].annotate(f"Peak gap\n{upper-lower:.2f} pp",xy=(bracket_x,(lower+upper)/2),
                     xytext=(5,0),textcoords="offset points",ha="left",va="center",
                     color=ink,fontsize=7.3 if single_row else 9.3,fontweight="bold")
    if single_row:
        axes[2].text(.02,.98,"Mean ± 1 SD (n=5)",transform=axes[2].transAxes,va="top",fontsize=8)
        fig.legend(*axes[2].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.004),
                   ncol=2,frameon=False,fontsize=8.5)
    else:
        axes[2].set_title("Bands: mean ± 1 SD (n=5)",loc="right",fontsize=9.2,pad=6,color=ink)
        axes[2].legend(loc="upper left",ncol=2,frameon=True,edgecolor="none",
                       facecolor="white",framealpha=1,fontsize=9.1,handlelength=2)
    basename = "fig4_seed_deployment_row" if single_row else "fig4_seed_deployment"
    for ext in ("pdf","svg","png"):
        fig.savefig(OUT / f"{basename}.{ext}",dpi=300,facecolor="white")
    plt.close(fig)
    return pd.DataFrame(summary)


def write_caption(data, curves):
    native = data.loc[data.method == "ip"].groupby(["dataset", "family"]).recall_pct.mean()
    peak_gap = curves.groupby("protocol").mean_pct.max()
    caption = (
        "**Figure 4. Seed-dependent rescoring preferences and cross-period deployment stability.** "
        "(a) Across five GraphSAGE+GRU checkpoints, γ=1 offers a robust compromise among "
        "plateaus, intermediate peaks, and increasing responses. "
        "(b) EvolveGCN-O seeds 101–103 peak at γ=0, whereas seeds 104–105 benefit from "
        "stronger angular weighting. Dark circles in (a) and (b) mark seed-specific grid maxima, "
        "including ties. Dashed vertical lines mark the fixed default γ=1. "
        "(c) On the second LANL period, lines show mean Argus-IP event recall across the same "
        "five seeds under each deployment protocol. Bands show ±1 sample standard deviation. "
        f"The two grid peaks differ by {peak_gap['temporal_transfer'] - peak_gap['temporal']:.2f} percentage points.\n\n"
        "Native inner-product Event Recall@50/h on the corresponding five-seed cohorts was "
        f"{native['development','sage_gru']:.2f}% for GraphSAGE+GRU and "
        f"{native['development','evolvegcn_o']:.2f}% for EvolveGCN-O. For Argus-IP on the second period, "
        f"it was {native['temporal_transfer','argus_ip']:.2f}% with frozen weights and carried states "
        f"and {native['temporal','argus_ip']:.2f}% with independent retraining.\n"
    )
    (OUT / "caption.md").write_text(caption, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-row", action="store_true")
    args = parser.parse_args()
    if args.single_row:
        plot(pd.read_csv(OUT / "verified_seed_grid.csv"), single_row=True)
        raise SystemExit
    data = audit()
    OUT.mkdir(exist_ok=True)
    summary = plot(data)
    data.to_csv(OUT / "verified_seed_grid.csv",index=False)
    summary.to_csv(OUT / "protocol_curves.csv",index=False)
    write_caption(data, summary)
