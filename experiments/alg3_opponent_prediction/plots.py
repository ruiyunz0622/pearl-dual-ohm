"""Draw Experiment A from the checked, per-configuration summaries."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
TAUS = (1, 5, 20)
COUPLINGS = (1, 3, 10, 30, 100)
BUDGET = 200_000
INK, MUTED, GRID = "#191919", "#626872", "#e3e7eb"
# Different shapes, sizes and dashes keep coincident curves visible, especially M1/M2.
STYLES = {
    "M0": dict(color="#257de0", marker="o", ms=8.0, ls="-", lw=2.0),
    "M1": dict(color="#df631d", marker="s", ms=6.0, ls="-", lw=2.5),
    "M2": dict(color="#007e71", marker="D", ms=4.8, ls="--", lw=1.8),
    "M3": dict(color="#794ab1", marker="^", ms=3.3, ls=":", lw=1.8),
}
LABELS = ("M0  PEARL", "M1  Ghost ramp", "M2  Algorithm 3", r"M3  Constant $\theta=0.8$")


def finish(fig, name):
    fig.savefig(FIGURES / name, dpi=180, facecolor="white")
    plt.close(fig)


def curves(ax, xs, data, budget=None):
    """Draw only first hits. Keep failed searches separate from finite measurements."""
    missing = any(None in values for values in data.values())
    if missing and budget is not None:
        ax.axhline(budget, color=MUTED, lw=0.8, ls="--")
    for (key, style), label in zip(STYLES.items(), LABELS):
        values = data[key]
        ax.plot(xs, [v if v is not None else float("nan") for v in values],
                **style, label=label, markerfacecolor="none", markeredgewidth=1.25)
        for x, v in zip(xs, values):
            if v is None and budget is not None:
                ax.plot(x, budget, marker="x", ms=7, mew=1.6, color=style["color"])
    ax.set_xticks(xs, labels=[str(x) for x in xs])
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(MUTED)
    ax.tick_params(labelsize=9, colors=MUTED)
    ax.margins(x=0.065, y=0.10)


def g2(rows):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.1), sharey=True)
    fig.subplots_adjust(left=0.083, right=0.985, top=0.765, bottom=0.205, wspace=0.12)
    fig.text(0.022, 0.925, "G2. Communication rounds by coupling strength",
             weight="bold", color=INK, fontsize=14)
    for ax, tau in zip(axes, TAUS):
        data = {m: [rows["G2", b, tau, m]["rounds"] for b in COUPLINGS] for m in STYLES}
        ax.set_xscale("log")
        ax.set_yscale("log")
        curves(ax, COUPLINGS, data, BUDGET)
        ax.set_title(rf"$\tau={tau}$", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Coupling strength $b$")
    axes[0].set_ylabel("Fewest communication rounds $R$")
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(0.994, 0.97), frameon=False, ncol=4, fontsize=9)
    note = r"At $\tau=1$, M1 and M2 coincide. Each point uses its best tested stride."
    if any(row["rounds"] is None for row in rows.values() if row["game"] == "G2"):
        note += "   × on the dashed line means no tested stride reached the target in 200,000 rounds."
    fig.text(0.022, 0.04, note, fontsize=9.2, color=MUTED)
    finish(fig, "fig1_g2_rounds.png")


def g3(pairs, field, number, heading, ylabel, name):
    """Use the same scale in both panels and print the counts beneath each."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.0), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.77, bottom=0.39, wspace=0.13)
    fig.text(0.033, 0.932, f"G3. {heading}", weight="bold", color=INK, fontsize=15)
    caps = [("original", r"Original   $\alpha L_{\max}\leq 1$"),
            ("relaxed", r"Relaxed   $\alpha L_{\max}<2$")]
    for ax, (key, title) in zip(axes, caps):
        rows = {(r[key]["method"], r[key]["tau"]): r[key] for r in pairs}
        data = {m: [rows[m, tau][field] for tau in TAUS] for m in STYLES}
        curves(ax, TAUS, data)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
        ax.set_xlim(0, 21)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"Local steps per round $\tau$", fontsize=10)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        table = ax.table(cellText=[[m] + [count(v) for v in data[m]] for m in STYLES],
                         colLabels=["Method"] + [rf"$\tau={t}$" for t in TAUS],
                         cellLoc="right", colLoc="right", bbox=[0, -0.91, 1, 0.61])
        table.auto_set_font_size(False)
        for (i, j), cell in table.get_celld().items():
            cell.visible_edges = "B"
            cell.set_edgecolor(GRID)
            cell.set_linewidth(0.7)
            color = MUTED if not i else (STYLES[list(STYLES)[i-1]]["color"] if not j else INK)
            cell.set_text_props(color=color, fontsize=9.5, ha="right" if j else "left")
    axes[0].set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.021, 0.915), frameon=False, ncol=4, fontsize=9.5)
    finish(fig, f"fig{number}_g3_{name}.png")


def count(value):
    return "—" if value is None else f"{value:,}"


def decimal(value, spec):
    return "—" if value is None else format(value, spec)


def grid_table(rows):
    fig = plt.figure(figsize=(10.8, 11))
    ax = fig.add_axes([0.04, 0.025, 0.92, 0.95])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0, 0.97, "G3 and G4. Results by method and local step count",
            fontsize=15, weight="bold", color=INK)
    ax.text(0, 0.943, "The best stride minimizes rounds. The stable stride is the largest stable value tested.",
            fontsize=10, color=MUTED)
    xs = (0.025, 0.090, 0.43, 0.56, 0.715, 0.841, 0.984)
    labels = (r"$\tau$", "Method", "Stable stride", "Rounds", "Best stride", "Local steps", "Contraction")
    for game, top, title in [("G3", 0.90, "G3. Spread own curvature"),
                             ("G4", 0.466, r"G4. PEARL quadratic game ($L_B=10$)")]:
        ax.text(0, top, title, weight="bold", fontsize=11.5, color=INK)
        for j, (x, label) in enumerate(zip(xs, labels)):
            ax.text(x, top - 0.031, label, fontsize=9.5, color=MUTED,
                    ha="left" if j < 2 else "right")
        for i, tau in enumerate(TAUS):
            y0 = top - 0.056 - i * 0.115
            ax.axhline(y0 + 0.014, color=GRID, lw=1.0)
            ax.text(xs[0], y0, str(tau), va="center", fontsize=10, color=INK)
            for k, (method, label) in enumerate(zip(STYLES, LABELS)):
                y = y0 - k * 0.026
                r = rows[game, None, tau, method]
                ax.text(xs[1], y, label, va="center", fontsize=9.5, color=STYLES[method]["color"])
                stable = decimal(r["stable_stride"], ".7g") + ("*" if r["cap_limited"] else "")
                cells = (stable, count(r["rounds"]), decimal(r["best_stride"], ".7g"),
                         count(r["local_steps"]), decimal(r["contraction"], ".7f"))
                for x, v in zip(xs[2:], cells):
                    ax.text(x, y, v, ha="right", va="center", color=INK, fontsize=9.5)
    ax.axhline(0.083, color=GRID, lw=1)
    ax.text(0, 0.057, r"*  The stride reached the search cap $\tau/L_{\max}$. A dash marks an unavailable value.",
            color=MUTED, fontsize=9.5)
    ax.text(0, 0.031, r"Local steps are $\tau R$ per player. Contraction is the geometric mean residual ratio over the final 20% of rounds.",
            color=MUTED, fontsize=9.5)
    finish(fig, "table_g3_g4.png")


def main():
    FIGURES.mkdir(exist_ok=True)
    pairs = json.loads((HERE / "results" / "g3_caps.json").read_text())["comparisons"]
    g3(pairs, "rounds", 2, "Communication rounds under two step limits",
       "Fewest communication rounds $R$", "rounds")
    g3(pairs, "local_steps", 3, "Gradient work under two step limits",
       r"Local steps per player $\tau R$", "work")
    if "--g3-only" in sys.argv:
        return
    with (HERE / "results" / "summary.json").open() as f:
        summary = json.load(f)
    rows = {(r["game"], r["b"] if r["game"] == "G2" else None, r["tau"], r["method"]): r
            for r in summary}
    g2(rows)
    grid_table(rows)


if __name__ == "__main__":
    main()
