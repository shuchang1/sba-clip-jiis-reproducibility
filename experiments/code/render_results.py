"""Regenerate the submission tables and shot figure from the experimental results."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parents[1] / "data"
DS = {"eurosat": "EuroSAT", "ucmerced": "UC Merced"}
LABELS = DS
SHOTS = (4, 8, 16)
RANK = ("sba", "residual_consistency", "text_probe")
MAIN_REF = ("residual_consistency", "text_probe", "taskres", "clap_native", "clap_selected", "proker_grid")
METHOD = {
    "sba": "SBA-CLIP", "residual_consistency": "Residual-consistency",
    "text_probe": "Text-initialized probe", "zeroshot": "Zero-shot CLIP",
    "proker_fixed": "ProKeR (fixed)", "proker_grid": "ProKeR (grid)",
    "taskres": "TaskRes (cached)", "clap_native": "CLAP (validation-free)",
    "clap_selected": "CLAP (selected)", "shared_threshold": "Shared threshold",
    "two_sided": "Two-sided penalty", "shared_denominator": "Shared denominator",
}
SHORT = {**METHOD, "text_probe":"Text-initialized probe", "residual_consistency":"Residual-consistency"}
BASE = tuple(METHOD)[:9]
MAIN = list(BASE)
ABLATION = list(METHOD)[9:]
METRICS = ("top1", "macro_f1", "balanced_accuracy")


def describe(row,key="top1",digits=3,latex=False):
    ave,sd=(float(row[key+tail]) for tail in ("_mean","_sample_sd"))
    if latex:
        return "$"+f"{ave:.{digits}f}"+r"\pm "+f"{sd:.{digits}f}$"
    return f"{ave:.{digits}f} ± {sd:.{digits}f}"


def diff(row):
    return float(row["mean_diff_pp"])


def write_rows(name,command,rows):
    separator = r" \\" + "\n"
    body = "".join(" & ".join(str(x) for x in row) + separator for row in rows)
    (PAPER/name).write_text(fr"\newcommand{{\{command}}}{{%"+"\n"+body+"}\n")


def write_tables(seeds,stats,pairs,per_seed,confirm,gallery,heldout):
    write_rows("top1-rows.tex","RetainedAccuracyRows",
               [[METHOD[m],*(describe(stats["b32",d,16,m],latex=True) for d in DS)] for m in BASE])
    write_rows("paired-rows.tex","RetainedPairRows",
               [[METHOD[m],*(f'{diff(pairs["b32",d,16,m]):+.3f}' for d in DS)] for m in MAIN_REF])
    write_rows("ablation-rows.tex","RetainedAblationRows",
               [[METHOD[m],*(f'{diff(pairs["b32",d,16,m]):+.3f}' for d in DS)] for m in ABLATION])
    write_rows("domain-rows.tex","RetainedDomainRows",[
        ["EuroSAT confirmation top-1",*(describe(confirm[m],digits=2,latex=True) for m in RANK)],
        ["UC Merced B/16 top-1",*(describe(stats["b16","ucmerced",16,m],digits=2,latex=True) for m in RANK)],
        ["UC Merced gallery mAP",*(describe(gallery[m],"map",digits=2,latex=True) for m in RANK)],
    ])
    write_rows("seed-rows.tex","RetainedSeedRows",
               [[seed,*(f"{per_seed['b32',d,16,m,seed]:.2f}" for d in DS for m in RANK)] for seed in seeds])
    nums={}
    for d,tag in (("eurosat","EU"),("ucmerced","UC")):
        nums[tag+"RetainedAcc"]=f'{float(stats["b32",d,16,"sba"]["top1_mean"]):.3f}'
        nums[tag+"RetainedText"]=f'{diff(pairs["b32",d,16,"text_probe"]):.3f}'
        nums[tag+"RetainedRes"]=f'{diff(pairs["b32",d,16,"residual_consistency"]):.3f}'
    for m,tag in zip(RANK,("SBA","Res","Text"),strict=True):
        nums[tag+"GalleryMAP"]=f'{float(gallery[m]["map_mean"]):.3f}'
        nums[tag+"HeldoutExcess"]=f'{float(heldout[m]["heldout_positive_excess_mean"]):.3f}'
        nums[tag+"ViewDisagreement"]=f'{float(heldout[m]["heldout_view_disagreement_mean"])*100:.2f}'
    nums["RetainedSeedIDs"]=", ".join(map(str,seeds))
    (PAPER/"retained-values.tex").write_text("".join(fr"\newcommand{{\{name}}}{{{value}}}"+"\n" for name,value in nums.items()))


def draw_curves(stats):
    style={
        "sba":("#121826","o","-"), "residual_consistency":("#b34812","D","--"),
        "text_probe":("#23548c","s",":"), "proker_fixed":("#77694d","v","--"),
        "proker_grid":("#6f428b","^","-."), "taskres":("#286a41","P","-"),
        "clap_native":("#a22555","X","--"), "clap_selected":("#007b82","h",":"),
    }
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
    })
    # The journal's smallcondensed text block is about 4.8 in wide.
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 3.2))
    fig.subplots_adjust(left=0.128, right=0.986, top=0.903, bottom=0.395, wspace=0.40)
    handles=[]
    for i,(d,ax) in enumerate(zip(DS,axes,strict=True)):
        for m,(color,marker,line) in style.items():
            ys=[float(stats["b32",d,sh,m]["top1_mean"]) for sh in SHOTS]
            handle,=ax.plot(SHOTS,ys,color=color,marker=marker,ls=line,label=SHORT[m],
                            linewidth=1.40 if m=="sba" else 1.02,markersize=3.8)
            if i==0:
                handles.append(handle)
        ax.set_title(LABELS[d], loc="left", fontweight="bold", fontsize=9.5)
        ax.set_xticks(SHOTS)
        ax.set_xlim(3,17)
        ax.set_xlabel("Fitting images per class")
        ax.set_ylabel("Mean top-1 (%)")
        ax.grid(axis="y",color="#dbe2e7",lw=.7)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(direction="out",length=3)
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncols=2,
        frameon=False, fontsize=8.7, handlelength=1.8, handletextpad=0.55,
        columnspacing=1.7, labelspacing=0.55, borderaxespad=0,
    )
    fig.savefig(PAPER/"Fig2.pdf")
    plt.close(fig)


def format_row(values):
    return " & ".join(str(v) for v in values)+r" \\"+"\n"


def table(caption,label,cols,header,body):
    return "\n".join([
        r"\begin{table}[!htbp]",fr"\caption{{{caption}}}",fr"\label{{{label}}}",
        r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        fr"\begin{{tabular*}}{{\linewidth}}{{@{{}}l@{{\extracolsep{{\fill}}}}{cols}@{{}}}}",
        r"\toprule",format_row(header).rstrip(),r"\midrule",
        "".join(format_row(r) for r in body).rstrip(),
        r"\bottomrule",r"\end{tabular*}",r"\end{table}","",
    ])


def metric(row,name,digits=2):
    return "$"+f"{float(row[name+'_mean']):.{digits}f}"+r"\pm "+f"{float(row[name+'_sample_sd']):.{digits}f}$"


def supp_tables():
    scores={(r["encoder"],r["dataset"],int(r["shot"]),r["method"]):r for r in rows(DATA/"classification-summary.csv")}
    diff={(r["encoder"],r["dataset"],int(r["shot"]),r["reference"],r["metric"]):float(r["mean_diff_pp"])
          for r in rows(DATA/"descriptive-paired-differences.csv")}
    panels=[]
    for d,label in DS.items():
        records=[]
        for shot in (4,8,16):
            for i,m in enumerate(MAIN+(ABLATION if shot==16 else [])):
                r=scores["b32",d,shot,m]
                records.append([shot if i==0 else "",METHOD[m],*(metric(r,k) for k in METRICS)])
        panels.append(table(
            f"{label} B/32 classification across the 15 seeds (mean and sample standard deviation in percent).",
            f"sup:retained-{d}","lrrr",("Shots","Method","Top-1","Macro F1","Balanced acc."),records))
    contrasts=[]
    for d,label in DS.items():
        for shot in (4,8,16):
            contrasts.append([label if shot==4 else "",shot,
                              *(f"{diff['b32',d,shot,k,'top1']:+.3f}" for k in
                                ("residual_consistency","text_probe","taskres","clap_native","clap_selected","proker_grid"))])
    panels.append(table("Descriptive B/32 top-1 contrasts in percentage points. Each cell is SBA-CLIP minus the indicated reference within the same seeds.",
                        "sup:retained-pairs","rrrrrrr",("Dataset","Shots","Residual","Text","TaskRes","CLAP-VF","CLAP-S","ProKeR-G"),contrasts))
    (PAPER/"supp-retained-classification.tex").write_text("\n".join(panels))
    su={(r["dataset"],r["method"]):r for r in rows(DATA/"support-diagnostics-summary.csv")}
    hd={r["method"]:r for r in rows(DATA/"heldout-view-summary.csv")}
    allm=["sba","residual_consistency","text_probe",*ABLATION]
    diag=[]
    for d,label in DS.items():
        drows=[]
        for m in allm:
            o=su[d,m]
            drows.append([METHOD[m],f'{float(o["initial_penalty_mean"]):.3f}',
                          f'{float(o["excess_mean"]):.3f}',f'{100*float(o["violation_fraction_mean"]):.1f}',
                          f'{float(o["selected_update_mean"]):.1f}'])
        diag.append(table(f"{label} B/32 16-shot support diagnostics averaged across the 15 seeds.",
                          f"sup:retained-support-{d}","rrrr",("Method","Init. penalty","Excess","Violation (\\%)","Chosen step"),drows))
    diag.append(table("Held-out UC Merced reflection and crop diagnostics at 16 shots, averaged across the 15 seeds.",
                      "sup:retained-heldout","rrr",("Method","Mean excess","Violation (\\%)","Disagreement (\\%)"),
                      [[METHOD[m],f'{float(hd[m]["heldout_positive_excess_mean"]):.3f}',
                        f'{100*float(hd[m]["heldout_violation_fraction_mean"]):.1f}',
                        f'{100*float(hd[m]["heldout_view_disagreement_mean"]):.2f}'] for m in allm]))
    (PAPER/"supp-retained-diagnostics.tex").write_text("\n".join(diag))
    confirm=rows(DATA/"confirmation-summary.csv")
    gallery=rows(DATA/"gallery-summary.csv")
    other=[]
    other.append(table("Top-1, macro F1 and balanced accuracy on the disjoint EuroSAT replay cohort with outcome-selected heads, in percent.",
                       "sup:retained-confirm","rrr",("Method","Top-1","Macro F1","Balanced acc."),
                       [[METHOD[r["method"]],*(metric(r,k) for k in METRICS)] for r in confirm]))
    other.append(table("UC Merced ViT-B/16 at 16 shots (mean and sample standard deviation in percent).",
                       "sup:retained-b16","rrr",("Method","Top-1","Macro F1","Balanced acc."),
                       [[METHOD[m],*(metric(scores["b16","ucmerced",16,m],k) for k in METRICS)] for m in MAIN[:4]]))
    other.append(table("Fixed-gallery retrieval quality. Values give percentages (mean and sample standard deviation).",
                       "sup:retained-gallery","rrr",("Method","Precision@10","Recall@10","mAP"),
                       [[METHOD[r["method"]],*(metric(r,k) for k in ("precision_at_k","recall_at_k","map"))] for r in gallery]))
    times={}
    for row in rows(DATA/"gallery-per-seed.csv"):
        t=times.setdefault(row["method"],[[],[]])
        t[0].append(float(row["head_update_seconds"]))
        t[1].append(1000*float(row["gallery_rank_median_seconds"]))
    other.append(table("Fixed-gallery timing at 16 shots. Update time includes fitting and checkpoint selection. "
                       "Reranking time is the mean and sample standard deviation of per-seed medians over the benchmark repeats.",
                       "sup:retained-gallery-time","rr",("Head","Update (s)","Rerank (ms)"),
                       [[METHOD[m],*(f"{mean(v):.3f} $\\pm$ {stdev(v):.3f}" for v in times[m])] for m in MAIN[:3]]))
    (PAPER/"supp-retained-secondary.tex").write_text("\n".join(other))



def rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    global PAPER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output directory for LaTeX tables and Fig2.pdf")
    args = parser.parse_args()
    PAPER = args.output
    PAPER.mkdir(parents=True, exist_ok=True)

    seeds = sorted(int(r["seed"]) for r in rows(DATA / "experiment-seeds.csv"))
    stats = {(r["encoder"], r["dataset"], int(r["shot"]), r["method"]): r
             for r in rows(DATA / "classification-summary.csv")}
    pairs = {(r["encoder"], r["dataset"], int(r["shot"]), r["reference"]): r
             for r in rows(DATA / "descriptive-paired-differences.csv") if r["metric"] == "top1"}
    per_seed = {(r["encoder"], r["dataset"], int(r["shot"]), r["method"], int(r["seed"])): float(r["top1"])
                for r in rows(DATA / "classification-per-seed.csv")}
    confirm = {r["method"]: r for r in rows(DATA / "confirmation-summary.csv")}
    gallery = {r["method"]: r for r in rows(DATA / "gallery-summary.csv")}
    heldout = {r["method"]: r for r in rows(DATA / "heldout-view-summary.csv")}
    write_tables(seeds, stats, pairs, per_seed, confirm, gallery, heldout)
    draw_curves(stats)
    supp_tables()


if __name__ == "__main__":
    main()
