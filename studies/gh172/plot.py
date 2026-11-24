"""Figure for the #172 study: size of each null scheme vs intercept strength."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {  # scheme: (label, color, marker, linestyle)
    "A": ("A: coordinate permutation", "#2a78d6", "o", "-"),
    "B_raw": ("B raw: Freedman-Lane", "#eb6834", "s", "-"),
    "B_df": ("B df: rescaled residuals", "#1baf7a", "^", "-"),
    "C": ("C: parametric bootstrap", "#4a3aa7", "D", "-"),
    "B_oracle": ("B oracle: true H0 mean", "#8a8985", "v", ":"),
    "C_oracle": ("C oracle: true H0 mean", "#52514e", "P", ":"),
}
PANELS = {"iid": "Independent covariates", "smooth": "Spatially smooth covariates"}

tab = pd.read_csv(HERE / "results.csv")
tab = tab[(tab.scenario == "size") & (tab.term == "constant_slopes")]

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK})
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, dpi=160)
for ax, (cov, title) in zip(axes, PANELS.items()):
    ax.axhline(5, color=INK, lw=1.2, ls="--", zorder=1)
    for i, (s, (label, color, marker, ls)) in enumerate(STYLE.items()):
        g = tab[(tab.covariates == cov) & (tab.scheme == s)].sort_values("strength")
        ax.errorbar(  # small x offset so overlapping schemes stay visible
            g.strength + (i - 2.5) * 0.03,
            100 * g.reject,
            yerr=196 * g.mc_se,
            color=color,
            marker=marker,
            ms=7,
            mec="white",
            mew=0.8,
            lw=2,
            ls=ls,
            elinewidth=1,
            label=label,
            zorder=3,
        )
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xticks(sorted(tab.strength.unique()))
    ax.set_xlabel("Intercept strength")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
axes[0].set_ylabel("Rejection rate of constant slopes (%)")
axes[0].set_ylim(bottom=-1)
axes[1].text(1.5, 3.1, "nominal 5%", color=MUTED, fontsize=9, ha="center")
c = tab.iloc[0]
fig.suptitle("Size of the spatial variability test at a fixed GWR bandwidth", x=0.01, ha="left")
fig.text(
    0.01,
    0.01,
    f"n = {c.n} grid, {c.replicates} replicates, {c.permutations} draws per test,"
    " bars: 95% Monte Carlo interval. Points are offset sideways.",
    color=MUTED,
    fontsize=8.5,
)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.04))
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(HERE / "size_vs_strength.png")
