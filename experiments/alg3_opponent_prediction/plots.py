"""Draw Experiment A from the checked, per-configuration summaries."""
import json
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


def g3(rows, field, number, heading, ylabel, name):
    """Print the precise values alongside the lines, including any exact ties."""
    fig = plt.figure(figsize=(10.2, 4.8))
    fig.text(0.032, 0.91, f"G3. {heading}", weight="bold", color=INK, fontsize=14)
    ax = fig.add_axes([0.103, 0.19, 0.446, 0.635])
    data = {m: [rows["G3", None, tau, m][field] for tau in TAUS] for m in STYLES}
    curves(ax, TAUS, data)
    ax.set_xlim(0, 21)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel(ylabel)
    ax.set_xlabel(r"Local steps per round $\tau$")
    table = fig.add_axes([0.58, 0.25, 0.396, 0.52])
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.axis("off")
    cols = (0.59, 0.78, 0.98)
    table.text(0.012, 0.933, "Method", color=MUTED, fontsize=9)
    for x, tau in zip(cols, TAUS):
        table.text(x, 0.933, rf"$\tau={tau}$", ha="right", color=MUTED, fontsize=9)
    for i, ((key, style), label) in enumerate(zip(STYLES.items(), LABELS)):
        y = 0.79 - 0.205 * i
        table.axhline(y + 0.095, color=GRID, lw=0.8)
        table.plot([0.015, 0.055, 0.095], [y]*3, markevery=[1], markerfacecolor="none",
                   markeredgewidth=1.25, **style)
        table.text(0.119, y, label, va="center", color=INK, fontsize=9)
        for x, v in zip(cols, data[key]):
            table.text(x, y, count(v), va="center", ha="right", color=INK, fontsize=10)
    note = "All methods use the same game and starting point. Each method and local step count has its own stride search."
    if any(None in values for values in data.values()):
        note = "A dash in the table means no tested stride reached the target within the round budget."
    fig.text(0.032, 0.038, note, fontsize=9, color=MUTED)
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
    with (HERE / "results" / "summary.json").open() as f:
        summary = json.load(f)
    rows = {(r["game"], r["b"] if r["game"] == "G2" else None, r["tau"], r["method"]): r
            for r in summary}
    FIGURES.mkdir(exist_ok=True)
    g2(rows)
    g3(rows, "rounds", 2, "Communication rounds by local step count", "Fewest communication rounds $R$", "rounds")
    g3(rows, "local_steps", 3, "Local gradient work by local step count", r"Local steps per player $\tau R$", "work")
    grid_table(rows)


if __name__ == "__main__":
    main()
