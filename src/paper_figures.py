"""Publication-quality figures for the "Loop or Drop?" study.

Reads runs/*/summary.json + metrics.jsonl and ledger/protocol_audit.json, writes vector PDF and
300-dpi PNG to figures/paper/. Works with any number of seeds: individual seeds are always drawn;
95% t-intervals appear once a variant has >= 2 seeds.

    python src/paper_figures.py
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "paper"
N_LAYERS = 30
ONE_COL, TWO_COL = 3.4, 7.0  # inches (typical two-column paper)

# Okabe–Ito colour-blind-safe palette, one fixed colour per variant across every figure.
VARIANTS = {
    "full_ft":                   ("Full fine-tune",            "#000000", "o"),
    "loop_r2":                   ("Loop ×2 (+6 depth)",        "#0072B2", "s"),
    "compress_drop":             ("Drop 18–23",                "#D55E00", "v"),
    "compress_loop2":            ("Drop 18–23 + loop ×2",      "#009E73", "^"),
    "compress_loop2_inject":     ("+ injection",               "#CC79A7", "D"),
    "compress_loop2_inject_glr": ("+ injection (gate LR)",     "#E69F00", "P"),
}
INTACT = ["full_ft", "loop_r2"]
COMPRESSED = ["compress_drop", "compress_loop2", "compress_loop2_inject", "compress_loop2_inject_glr"]
PLANS = {  # for the schematic; mirrors configs/*.yaml
    "full_ft": "0-29",
    "loop_r2": "0-11, (12-17)x2, 18-29",
    "compress_drop": "0-11, 12-17, 24-29",
    "compress_loop2": "0-11, (12-17)x2, 24-29",
}

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# ---------------------------------------------------------------------------------- data
def t95(n: int) -> float:
    table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
    return table.get(n, 1.96)


def mean_ci(xs):
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return xs.mean(), None
    return xs.mean(), t95(len(xs)) * xs.std(ddof=1) / math.sqrt(len(xs))


def load_runs():
    runs = defaultdict(dict)  # variant -> seed -> (summary, metrics)
    for d in sorted((ROOT / "runs").glob("*_s*")):
        s = d / "summary.json"
        if not s.exists():
            continue
        variant, seed = d.name.rsplit("_s", 1)
        metrics = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l]
        runs[variant][int(seed)] = (json.loads(s.read_text()), metrics)
    return runs


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name)


def seeds_note(runs, keys) -> str:
    ns = sorted({len(runs[k]) for k in keys if k in runs})
    return "n = " + "/".join(map(str, ns)) + " seed(s)"


def panel_label(ax, letter: str) -> None:
    """Prefix the panel title with a bold letter, left-aligned (avoids overlapping the title)."""
    title = ax.get_title()
    ax.set_title("")
    ax.set_title(f"$\\bf{{{letter}}}$  {title}", loc="left")


SHORT = {"full_ft": "Full FT", "loop_r2": "Loop ×2", "compress_drop": "Drop",
         "compress_loop2": "Drop +\nloop ×2", "compress_loop2_inject": "+ inj.",
         "compress_loop2_inject_glr": "+ inj.\n(gate LR)"}


# ------------------------------------------------------------------ Fig 1: architecture
def parse_slots(plan: str):
    slots = []
    for tok in [t.strip() for t in plan.split(",")]:
        if tok.startswith("("):
            rng, reps = tok[1:].split(")x")
            lo, hi = map(int, rng.split("-"))
            for k in range(int(reps)):
                slots += [(i, k) for i in range(lo, hi + 1)]
        else:
            lo, hi = (map(int, tok.split("-")) if "-" in tok else (int(tok), int(tok)))
            slots += [(i, -1) for i in range(lo, hi + 1)]
    return slots


def fig_architecture():
    cmap = mpl.colormaps["Greys"]
    rows = [("full_ft", "Full model (baseline)"), ("loop_r2", "Loop ×2, nothing removed"),
            ("compress_drop", "Drop layers 18–23"), ("compress_loop2", "Drop 18–23 + loop 12–17 ×2")]
    fig, ax = plt.subplots(figsize=(TWO_COL, 2.35))
    w, h, gap = 0.19, 0.62, 0.012
    for r, (key, title) in enumerate(rows):
        y = len(rows) - 1 - r
        slots = parse_slots(PLANS[key])
        for j, (layer, it) in enumerate(slots):
            x = 1.85 + j * (w + gap)
            shade = 0.18 + 0.62 * layer / (N_LAYERS - 1)
            face = cmap(shade) if it < 0 else ("#56B4E9" if it == 0 else "#0072B2")
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.03",
                                        fc=face, ec="white", lw=0.4))
            if layer % 6 == 0 or (it >= 0 and layer == 12):
                ax.text(x + w / 2, y + h + 0.05, str(layer), ha="center", va="bottom", fontsize=5.2,
                        color="#333333")
        n = len(slots)
        uniq = len({l for l, _ in slots})
        ax.text(1.75, y + h / 2, title, ha="right", va="center", fontsize=7.2)
        ax.text(1.85 + 36 * (w + gap) + 0.1, y + h / 2, f"depth {n}\n{uniq} unique",
                ha="left", va="center", fontsize=6.3, color="#333333")
        if key.startswith("compress"):
            ax.text(1.85 + n * (w + gap) + 0.02, y + h / 2, "", fontsize=6)
    handles = [Patch(fc=cmap(0.5), label="pretrained layer (shade = original index)"),
               Patch(fc="#56B4E9", label="looped block, iteration 1"),
               Patch(fc="#0072B2", label="looped block, iteration 2 (same weights)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, -0.3), ncol=3, fontsize=6.5)
    ax.set_xlim(0, 1.85 + 36 * (w + gap) + 0.9)
    ax.set_ylim(-0.15, len(rows) + 0.05)
    ax.axis("off")
    save(fig, "fig1_architecture")


# ------------------------------------------------- Fig 1b: node-link network schematic
def fig_network_schematic():
    """Node-link schematic of the two compressed arms. Circles stand for groups of hidden units
    (illustrative, not neuron counts); each column is a group of decoder layers."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle, FancyArrowPatch
    from matplotlib.path import Path as MPath

    xs = {"in": 1.3, "pre": 4.3, "loop": 7.5, "gone": 9.8, "post": 12.0, "out": 14.5}
    n_nodes, dy, rad = 6, 0.55, 0.19
    pre_c, loop_c = "#B0B0B0", "#56B4E9"

    fig, ax = plt.subplots(figsize=(TWO_COL, 4.7))

    def col_y(yc):
        return [yc + (i - (n_nodes - 1) / 2) * dy for i in range(n_nodes)]

    def draw_row(y0, looped, title, note):
        yc = y0 + 1.75
        ys = col_y(yc)
        order = ["in", "pre", "loop", "post", "out"]
        for a, b in zip(order[:-1], order[1:]):
            segs = [[(xs[a] + rad, ya), (xs[b] - rad, yb)] for ya in ys for yb in ys]
            ax.add_collection(LineCollection(segs, colors="#8a8a8a", linewidths=0.22, alpha=0.55, zorder=1))
        for key in order:
            fc = {"in": "white", "out": "white", "pre": pre_c, "post": pre_c,
                  "loop": loop_c if looped else pre_c}[key]
            ec = "#333333" if key in ("in", "out") else "#555555"
            for y in ys:
                ax.add_patch(Circle((xs[key], y), rad, fc=fc, ec=ec, lw=0.5, zorder=3))
        labels = {"in": "token\nembeddings", "pre": "layers\n0\u201311", "loop": "layers\n12\u201317",
                  "post": "layers\n24\u201329", "out": "next-token\nlogits"}
        for key, text in labels.items():
            ax.text(xs[key], yc - 1.62, text, ha="center", va="top", fontsize=6.2, color="#222222",
                    linespacing=1.05)
        ax.add_patch(Rectangle((xs["gone"] - 0.62, yc - 1.5), 1.24, 3.0, fc="white", ec="#999999",
                               lw=0.6, ls=(0, (3, 2)), zorder=2))
        ax.text(xs["gone"], yc, "layers\n18\u201323\nremoved", ha="center", va="center", fontsize=5.8,
                color="#777777", linespacing=1.1, zorder=3)
        if looped:
            ytop, x0 = yc + 1.5, xs["loop"]
            path = MPath([(x0 + 0.75, ytop), (x0 + 0.75, ytop + 0.95), (x0 - 0.75, ytop + 0.95),
                          (x0 - 0.75, ytop)], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
            ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                         color="#0072B2", zorder=4))
            ax.text(x0, ytop + 0.78, "run twice, same weights", ha="center", va="bottom", fontsize=6.2,
                    color="#0072B2")
        ax.text(0.1, y0 + 4.2, title, ha="left", va="bottom", fontsize=7.4)
        ax.text(15.6, y0 + 4.2, note, ha="right", va="bottom", fontsize=6.3, color="#444444")

    draw_row(5.6, False, "(a) Drop layers 18\u201323", "depth 24 \u00b7 24 unique layers")
    draw_row(0.1, True, "(b) Drop 18\u201323 + loop 12\u201317 \u00d72", "depth 30 \u00b7 24 unique layers")
    handles = [Patch(fc=pre_c, ec="#555555", label="pretrained layers, run once"),
               Patch(fc=loop_c, ec="#555555", label="looped block (same weights each pass)"),
               Patch(fc="white", ec="#333333", label="embedding / output")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=6.3,
              handlelength=1.2, columnspacing=1.4)
    ax.set_xlim(0, 15.7)
    ax.set_ylim(-0.2, 10.5)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fig10_network_schematic")


# ------------------------------------------------------- Fig 2: main result + loop-drop
def dot_ci(ax, runs, keys, metric="test_ppl"):
    for i, k in enumerate(keys):
        if k not in runs:
            continue
        label, color, marker = VARIANTS[k]
        vals = [runs[k][s][0][metric] for s in sorted(runs[k])]
        jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0.0]
        ax.scatter(i + np.asarray(jitter), vals, s=10, color=color, alpha=0.45, marker=marker,
                   lw=0, zorder=2)
        m, ci = mean_ci(vals)
        ax.errorbar(i + 0.28, m, yerr=ci if ci is not None else None, fmt=marker, color=color,
                    ms=4.2, capsize=2, lw=1, zorder=3)
    present = [k for k in keys if k in runs]
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([SHORT[k] for k in present])
    ax.set_xlim(-0.5, len(present) - 0.3)


def fig_main(runs):
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COL, 2.4),
                             gridspec_kw={"width_ratios": [1.0, 1.7, 1.15], "wspace": 0.55})
    pre = next(iter(next(iter(runs.values())).values()))[0]["zero_shot_test_ppl"]

    ax = axes[0]
    dot_ci(ax, runs, [k for k in INTACT if k in runs])
    ax.axhline(pre, color="#777777", ls=":", lw=0.9)
    ax.text(0.98, pre, "pretrained,\nno fine-tune", transform=ax.get_yaxis_transform(), ha="right",
            va="bottom", fontsize=6, color="#555555")
    ax.set_ylabel("WikiText-2 test perplexity ↓")
    ax.set_title("Intact (30 layers)")
    panel_label(ax, "a")

    ax = axes[1]
    dot_ci(ax, runs, [k for k in COMPRESSED if k in runs])
    ax.set_title("Compressed (24 unique layers)")
    panel_label(ax, "b")

    # paired loop - drop difference per seed (same seed => same data order)
    ax = axes[2]
    shown = 0
    for k in ["compress_loop2", "compress_loop2_inject", "compress_loop2_inject_glr"]:
        if k not in runs or "compress_drop" not in runs:
            continue
        common = sorted(set(runs[k]) & set(runs["compress_drop"]))
        if not common:
            continue
        d = [runs[k][s][0]["test_loss"] - runs["compress_drop"][s][0]["test_loss"] for s in common]
        label, color, marker = VARIANTS[k]
        ax.scatter([shown] * len(d), d, s=10, color=color, alpha=0.45, marker=marker, lw=0)
        m, ci = mean_ci(d)
        ax.errorbar(shown + 0.25, m, yerr=ci, fmt=marker, color=color, ms=4.2, capsize=2, lw=1)
        ax.text(shown + 0.25, m, f"  {m:+.4f}", fontsize=5.8, va="center", color=color)
        shown += 1
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xticks(range(shown))
    ax.set_xticklabels(["loop", "+inj.", "+inj.\n(gate LR)"][:shown])
    ax.set_xlim(-0.5, max(shown, 1) - 0.2)
    ax.set_ylabel("Δ test loss vs. drop (nats)")
    ax.set_title("Loop − drop (paired by seed)")
    ax.text(0.03, 0.6, "below 0 ⇒\nlooping helps", transform=ax.transAxes, fontsize=6,
            color="#555555", ha="left", va="center")
    panel_label(ax, "c")
    fig.text(0.5, -0.04, f"Points: individual seeds; markers with bars: mean ± 95% t-interval "
             f"({seeds_note(runs, INTACT + COMPRESSED)}). SmolLM2-135M, 300 steps × 2,048 tokens.",
             ha="center", fontsize=6.3, color="#444444")
    save(fig, "fig2_main_result")


# ------------------------------------------------------------- Fig 3: training dynamics
def band(ax, runs, k, field, smooth=1):
    curves = []
    for s in sorted(runs[k]):
        pts = [(r["step"] + 1, r[field]) for r in runs[k][s][1] if field in r]
        curves.append(pts)
    if not curves:
        return
    steps = [p[0] for p in curves[0]]
    L = min(len(c) for c in curves)
    arr = np.array([[p[1] for p in c[:L]] for c in curves])
    if smooth > 1:
        ker = np.ones(smooth) / smooth
        arr = np.array([np.convolve(a, ker, mode="valid") for a in arr])
        steps = steps[smooth - 1:L]
    else:
        steps = steps[:L]
    label, color, _ = VARIANTS[k]
    ax.plot(steps, arr.mean(0), color=color, label=label, lw=1.1)
    if len(arr) > 1:
        ax.fill_between(steps, arr.min(0), arr.max(0), color=color, alpha=0.18, lw=0)


def fig_dynamics(runs):
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COL, 2.2), gridspec_kw={"wspace": 0.38})
    for k in runs:
        if k in VARIANTS:
            band(axes[0], runs, k, "train_loss", smooth=25)
    axes[0].set(title="Training loss (25-step mean)", xlabel="step", ylabel="cross-entropy (nats)")
    for ax, group, title in [(axes[1], INTACT, "Validation loss — intact"),
                             (axes[2], COMPRESSED, "Validation loss — compressed")]:
        for k in group:
            if k in runs:
                band(ax, runs, k, "val_loss")
        ax.set(title=title, xlabel="step")
    axes[1].set_ylabel("cross-entropy (nats)")
    for ax, letter in zip(axes, "abc"):
        panel_label(ax, letter)
        ax.grid(alpha=0.25, lw=0.4)
    handles = [plt.Line2D([], [], color=VARIANTS[k][1], label=VARIANTS[k][0]) for k in VARIANTS if k in runs]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, -0.17, f"Lines: mean over seeds; shading: min–max across seeds ({seeds_note(runs, list(VARIANTS))}).",
             ha="center", fontsize=6.3, color="#444444")
    save(fig, "fig3_training_dynamics")


# ------------------------------------------------------------- Fig 4: loop-count sweep
def fig_sweep(runs):
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL * 0.72, 2.2), gridspec_kw={"wspace": 0.35})
    for ax, group, title in [(axes[0], ["loop_r2"], "Intact + loop"),
                             (axes[1], [k for k in COMPRESSED if k != "compress_drop"], "Compressed + loop")]:
        for k in group:
            if k not in runs:
                continue
            sw = [runs[k][s][0]["loop_sweep_val_loss"] for s in sorted(runs[k])]
            sw = [x for x in sw if x]
            if not sw:
                continue
            rs = sorted(map(int, sw[0]))
            arr = np.array([[x[str(r)] for r in rs] for x in sw])
            label, color, marker = VARIANTS[k]
            ax.plot(rs, arr.mean(0), marker=marker, ms=3.5, color=color, label=label)
            if len(arr) > 1:
                ax.fill_between(rs, arr.min(0), arr.max(0), color=color, alpha=0.18, lw=0)
        ax.axvline(2, color="#888888", ls="--", lw=0.8)
        ax.text(2.08, ax.get_ylim()[1], "trained r", fontsize=6, va="top", color="#666666")
        ax.set(title=title, xlabel="loop repetitions at test time, r")
        ax.grid(alpha=0.25, lw=0.4)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("validation loss (nats)")
    if "compress_drop" in runs:
        d = np.mean([runs["compress_drop"][s][0]["test_loss"] for s in runs["compress_drop"]])
        axes[1].text(0.98, 0.04, f"(drop control has no loop;\n test loss {d:.3f})",
                     transform=axes[1].transAxes, ha="right", fontsize=5.8, color="#555555")
    for ax, letter in zip(axes, "ab"):
        panel_label(ax, letter)
    save(fig, "fig4_loop_sweep")


# ------------------------------------------------------ Fig 5: where the weights moved
def fig_weight_change(runs):
    keys = [k for k in VARIANTS if k in runs]
    mat = np.full((len(keys), N_LAYERS), np.nan)
    for i, k in enumerate(keys):
        per = defaultdict(list)
        for s in runs[k]:
            for layer, v in runs[k][s][0]["weight_change_rel"].items():
                per[int(layer)].append(v)
        for layer, vs in per.items():
            mat[i, layer] = np.mean(vs)
    fig, ax = plt.subplots(figsize=(TWO_COL, 0.42 * len(keys) + 0.9))
    cmap = mpl.colormaps["viridis"].copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(mat * 100, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([VARIANTS[k][0] for k in keys])
    ax.set_xticks(range(0, N_LAYERS, 2))
    ax.set_xlabel("original pretrained layer index")
    ax.add_patch(Rectangle((11.5, -0.5), 6, len(keys), fill=False, ec="#D55E00", lw=1.0, ls="--"))
    ax.text(14.5, -0.75, "looped block (in loop variants)", ha="center", fontsize=6.3, color="#D55E00")
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("‖W₁ − W₀‖ / ‖W₀‖  (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.text(0, 1.12, "Grey cells: layer removed. Mean over seeds.", transform=ax.transAxes,
            fontsize=6.3, color="#444444")
    save(fig, "fig5_weight_change")


# ---------------------------------------------------- Fig 6: damage and recovery
def fig_recovery(runs):
    fig, ax = plt.subplots(figsize=(ONE_COL * 1.45, 2.4))
    stages = ["pretrained", "after surgery", "after fine-tune"]
    for k in VARIANTS:
        if k not in runs:
            continue
        ss = [runs[k][s][0] for s in runs[k]]
        y = [np.mean([s["zero_shot_test_ppl"] for s in ss]),
             np.mean([s["after_surgery_test_ppl"] for s in ss]),
             np.mean([s["test_ppl"] for s in ss])]
        label, color, marker = VARIANTS[k]
        ax.plot(range(3), y, marker=marker, ms=3.5, color=color, label=label, lw=1)
    ax.set_yscale("log")
    ax.set_yticks([15, 20, 30, 50, 100, 200, 300])
    ax.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xticks(range(3))
    ax.set_xticklabels(stages)
    ax.set_ylabel("test perplexity (log scale) ↓")
    ax.grid(alpha=0.25, lw=0.4, which="both", axis="y")
    ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "fig6_damage_recovery")


# ------------------------------------------------------ Fig 7: protocol audit matrix
def fig_audit():
    led = json.loads((ROOT / "ledger" / "protocol_audit.json").read_text())
    items, papers = led["items"], led["papers"]
    code = {"yes": 3, "partial": 2, "no": 0, "not found": 1, "n/a": -1}
    colors = {3: "#009E73", 2: "#F0E442", 1: "#D9D9D9", 0: "#D55E00", -1: "#FFFFFF"}
    sym = {3: "✓", 2: "◐", 1: "?", 0: "✗", -1: "–"}
    fig, ax = plt.subplots(figsize=(TWO_COL, 0.42 * len(papers) + 1.2))
    for i, p in enumerate(papers):
        for j, it in enumerate(items):
            c = code[p[it["key"]][0]]
            ax.add_patch(Rectangle((j, i), 0.96, 0.9, fc=colors[c], ec="white"))
            ax.text(j + 0.48, i + 0.45, sym[c], ha="center", va="center", fontsize=9, family="DejaVu Sans",
                    color="white" if c in (3, 0) else "#222222")
    ax.set_xlim(0, len(items))
    ax.set_ylim(len(papers), 0)
    ax.set_xticks([j + 0.48 for j in range(len(items))])
    ax.set_xticklabels([it["label"] for it in items], fontsize=6.5)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.45 for i in range(len(papers))])
    ax.set_yticklabels([p["short"] for p in papers], fontsize=6.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(fc=colors[v], ec="#999999", lw=0.4, label=f"{sym[v]} {n}")
               for n, v in [("reported", 3), ("partial", 2), ("not found (full text searched)", 1),
                            ("absent / stated limitation", 0), ("not applicable", -1)]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.02), ncol=5,
              prop={"family": "DejaVu Sans", "size": 6.3})
    ax.text(0, len(papers) + 1.05, "Full text incl. appendices checked 2026-11-30. Evidence and page for every cell: ledger/protocol_audit.json.", fontsize=5.6, color="#555555")
    save(fig, "fig7_protocol_audit")


# ------------------------------------------- Fig 8: reported gains vs benchmark noise
def fig_noise():
    led = json.loads((ROOT / "ledger" / "protocol_audit.json").read_text())["benchmark_claims"]
    rows = led["rows"]
    fig, ax = plt.subplots(figsize=(ONE_COL * 1.25, 2.6))
    n = np.logspace(np.log10(300), np.log10(20000), 200)
    for p, ls in [(0.5, "-"), (0.8, "--")]:
        half = 100 * 1.96 * np.sqrt(2 * p * (1 - p) / n)
        ax.plot(n, half, color="#555555", ls=ls, lw=0.9, label=f"95% CI half-width, unpaired, p={p}")
    benches = sorted({r["bench"] for r in rows})
    marks = dict(zip(benches, "osD^vP"))
    for r in rows:
        half = 100 * 1.96 * math.sqrt(2 * r["base"] * (1 - r["base"]) / r["n"])
        inside = r["delta_pp"] < half
        ax.scatter(r["n"], r["delta_pp"], marker=marks[r["bench"]], s=18,
                   fc="white" if inside else "#0072B2", ec="#0072B2", lw=0.9, zorder=3)
    for b in benches:
        ax.scatter([], [], marker=marks[b], s=18, fc="#0072B2", ec="#0072B2", label=b)
    ax.set_xscale("log")
    ax.set(xlabel="benchmark size (questions, log scale)", ylabel="reported gain (pp)")
    ax.legend(fontsize=5.6, loc="upper right", ncol=1)
    ax.grid(alpha=0.25, lw=0.4, which="both")
    ax.text(0.01, -0.33, "Gains: arXiv:2605.23872 Tab. 3. Hollow = gain below the unpaired 95% CI "
            "half-width\nat the reported base accuracy (conservative; a paired test on per-item "
            "outputs is tighter).\nSizes: lm-eval splits; Moonlight MMLU is a 1,500-question subset.",
            transform=ax.transAxes, fontsize=5.4, color="#555555", va="top")
    save(fig, "fig8_benchmark_noise")

# ------------------------------------------------------- Fig 9: token-budget sweep
BUDGETS = [(300, "", 614_400), (1000, "_1k", 2_048_000), (3000, "_3k", 6_144_000)]


def fig_budget(runs):
    ledger = ROOT / "ledger" / "paired_tests.json"
    tests = {(r["a"], r["b"]): r for r in json.loads(ledger.read_text())} if ledger.exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.4), gridspec_kw={"wspace": 0.38})
    pre = next(iter(next(iter(runs.values())).values()))[0]["zero_shot_test_ppl"]

    ax = axes[0]
    for base in ["compress_drop", "compress_loop2"]:
        label, color, marker = VARIANTS[base]
        xs, ms, cis = [], [], []
        for steps, suf, tok in BUDGETS:
            k = base + suf
            if k not in runs:
                continue
            vals = [runs[k][s][0]["test_ppl"] for s in sorted(runs[k])]
            ax.scatter([tok / 1e6] * len(vals), vals, s=8, color=color, alpha=0.45, marker=marker, lw=0)
            m, ci = mean_ci(vals)
            xs.append(tok / 1e6); ms.append(m)
        ax.plot(xs, ms, marker=marker, ms=3.8, color=color, label=label)
    ax.axhline(pre, color="#777777", ls=":", lw=0.9)
    ax.text(0.98, pre, "pretrained, intact", transform=ax.get_yaxis_transform(), ha="right",
            va="bottom", fontsize=6, color="#555555")
    ax.set_xscale("log")
    ax.set(xlabel="fine-tuning tokens (M)", ylabel="WikiText-2 test perplexity ↓",
           title="Test perplexity vs. budget")
    ax.set_xticks([b[2] / 1e6 for b in BUDGETS]); ax.set_xticklabels(["0.61", "2.05", "6.14"])
    ax.minorticks_off(); ax.grid(alpha=0.25, lw=0.4); ax.legend(loc="upper right")
    panel_label(ax, "a")

    ax = axes[1]
    eq = None
    for i, (steps, suf, tok) in enumerate(BUDGETS):
        r = tests.get(("compress_loop2" + suf, "compress_drop" + suf))
        if r is None:
            continue
        eq = r["delta_eq"]
        conf = r["kind"] == "confirmatory"
        color = VARIANTS["compress_loop2"][1]
        lo, hi = r["ci_test"]
        ax.errorbar(i, r["delta"], yerr=[[r["delta"] - lo], [hi - r["delta"]]], fmt="o" if conf else "o",
                    mfc=color if conf else "white", color=color, ms=4.2, capsize=2.5, lw=1)
        ax.scatter([i + 0.18] * len(r["per_seed"]), [p["delta"] for p in r["per_seed"]], s=8,
                   color=color, alpha=0.45, lw=0)
        ax.text(i - 0.12, r["delta"], f"{r['delta']:+.4f}", fontsize=5.8, ha="right", va="center",
                color=color)
    if eq is not None:
        ax.axhspan(-eq, eq, color="#999999", alpha=0.13, lw=0)
        ax.text(2.45, -eq + 0.001, f"equivalence margin ±{eq:.2f}", fontsize=5.8, ha="right",
                va="bottom", color="#555555")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xticks(range(len(BUDGETS)))
    ax.set_xticklabels([f"{b[0]:,}\n{'(expl.)' if b[0] == 300 else '(conf.)'}" for b in BUDGETS])
    ax.set_xlim(-0.6, 2.6)
    ax.set(xlabel="fine-tuning steps", ylabel="Δ test loss, loop − drop (nats)",
           title="Loop − drop, paired (< 0 ⇒ loop better)")
    panel_label(ax, "b")
    fig.text(0.5, -0.13, "Points: individual seeds. (b) Two-level paired bootstrap intervals: 97.5% for confirmatory "
             "budgets (filled; Bonferroni m = 2), 95% for the exploratory 300-step comparison (hollow).",
             ha="center", fontsize=6.1, color="#444444")
    save(fig, "fig9_budget_sweep")


def main() -> None:
    runs = load_runs()
    fig_architecture()
    fig_network_schematic()
    fig_audit()
    fig_noise()
    if runs:
        fig_main(runs)
        fig_dynamics(runs)
        fig_sweep(runs)
        fig_weight_change(runs)
        fig_recovery(runs)
        fig_budget(runs)


if __name__ == "__main__":
    main()
