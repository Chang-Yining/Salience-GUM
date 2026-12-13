"""Two easier-to-read views of the Exp 3 salience effect.

Figure 1 (figures/salience_profile_exp3.png): one panel per final model. For each salience score,
  the distribution of entity z-scores (violin) plus the mean with its 95% doc-bootstrap interval.
  z = within-document z-score of Surp(e); lower = the entity's head noun makes the doc easier to predict.
Figure 2 (figures/salience_heatmap_exp3.png): one panel per Pythia size with checkpoints.
  Cell = decrease in mean z vs score 0 (from results/dynamics/*.csv); hatched = 95% interval includes 0.

All splits (dev+test+train).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SPLITS = ["dev", "test", "train"]
FINAL_MODELS = ["distilgpt2", "pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b", "pythia-1.4b"]
DYNAMICS_MODELS = ["pythia-70m", "pythia-160m", "pythia-410m"]
N_BOOT = 1000

# score 0 = the gray reference group; scores 1-5 = ordinal blue ramp (validated: steps 250/350/450/550/650)
SCORE_COLORS = ["#b4b2a9", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", ["#e34948", "#f0efec", "#1c5cab"])


def entity_z(model, revision="main"):
    rows = pd.concat([pd.read_parquet(f"results/exp3/{s}/{model}_{revision}.parquet",
                                      columns=["doc_id", "entity_idx", "salience", "mean_surprisal"])
                      for s in SPLITS], ignore_index=True)
    ent = rows.groupby(["doc_id", "entity_idx", "salience"])["mean_surprisal"].mean().reset_index()
    ent["z"] = ent.groupby("doc_id")["mean_surprisal"].transform(lambda x: (x - x.mean()) / x.std())
    return ent


def mean_ci(ent, rng):
    """Mean z per salience score, with a 95% CI from resampling documents."""
    sums = ent.pivot_table(index="doc_id", columns="salience", values="z", aggfunc="sum", fill_value=0)
    counts = ent.pivot_table(index="doc_id", columns="salience", values="z", aggfunc="count", fill_value=0)
    n = len(sums)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)])
    m = (w @ sums.values) / (w @ counts.values)
    return m[0], np.quantile(m[1:], 0.025, axis=0), np.quantile(m[1:], 0.975, axis=0)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def profile_figure():
    # per model: a violin panel (all entities) above a zoomed panel (mean + 95% interval only)
    fig, axes = plt.subplots(4, 3, figsize=(10, 9.6), height_ratios=[3, 1.7, 3, 1.7])
    rng = np.random.default_rng(0)
    scores = list(range(6))
    for k, model in enumerate(FINAL_MODELS):
        ax, zoom = axes[2 * (k // 3), k % 3], axes[2 * (k // 3) + 1, k % 3]
        ent = entity_z(model)
        parts = ax.violinplot([ent.loc[ent.salience == s, "z"] for s in scores], positions=scores,
                              widths=0.8, showextrema=False)
        for body, color in zip(parts["bodies"], SCORE_COLORS):
            body.set_facecolor(color)
            body.set_edgecolor("none")
            body.set_alpha(0.45)
        mean, lo, hi = mean_ci(ent, rng)
        ax.scatter(scores, mean, s=24, color=INK, edgecolor="white", linewidth=1.2, zorder=4)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_title(model, fontsize=10, color=INK)
        ax.set_xticks(scores, [])
        ax.set_xlim(-0.6, 5.9)
        ax.set_ylim(-3, 3)
        style(ax)

        # zoomed panel: same x positions, y range tight around the means
        zoom.plot(scores, mean, color=INK_2, linewidth=1, zorder=2)
        zoom.errorbar(scores, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=INK,
                      elinewidth=2, capsize=4, capthick=2, zorder=3)
        zoom.scatter(scores, mean, s=40, c=SCORE_COLORS, edgecolor=INK, linewidth=1, zorder=4)
        zoom.text(5.3, mean[5], f"{mean[5]:+.2f}", va="center", fontsize=8, color=INK_2)
        zoom.text(0.3, mean[0], f"{mean[0]:+.2f}", va="center", fontsize=8, color=INK_2)
        zoom.axhline(0, color=INK_2, linewidth=0.8)
        zoom.set_xticks(scores)
        zoom.set_xlim(-0.6, 5.9)
        zoom.set_ylim(-0.8, 0.2)
        zoom.set_yticks([-0.8, -0.6, -0.4, -0.2, 0, 0.2])
        style(zoom)
    for zoom in axes[3]:
        zoom.set_xlabel("salience score (0 = not salient)", fontsize=9, color=INK_2)
    for row in (0, 2):
        axes[row, 0].set_ylabel("entity z-score\n(lower = easier)", fontsize=9, color=INK_2)
        axes[row + 1, 0].set_ylabel("mean z\n(zoomed)", fontsize=9, color=INK_2)
    fig.suptitle("Exp 3, all splits: entity z by salience score\n"
                 "upper panels: all entities (dot = mean); lower panels: mean with 95% doc-bootstrap interval",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig("figures/salience_profile_exp3.png", dpi=150)
    print("saved figures/salience_profile_exp3.png")


def heatmap_figure():
    groups = ["1", "2", "3", "4", "5"]
    tables = {m: pd.read_csv(f"results/dynamics/exp3_{m}_dev+test+train.csv") for m in DYNAMICS_MODELS}
    widths = [len(t) for t in tables.values()]
    fig, axes = plt.subplots(len(DYNAMICS_MODELS), 1, figsize=(10, 7.4),
                             gridspec_kw={"hspace": 0.9})
    norm = TwoSlopeNorm(vmin=-0.6, vcenter=0, vmax=0.6)
    for ax, (model, t) in zip(axes, tables.items()):
        values = t[[f"dz_{g}" for g in groups]].to_numpy().T             # (scores, checkpoints)
        includes_zero = (t[[f"dz_{g}_lo" for g in groups]].to_numpy().T <= 0)
        ax.imshow(values, cmap=DIVERGING, norm=norm, aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                if includes_zero[i, j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///",
                                               edgecolor="#b4b2a9", linewidth=0))
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if values[i, j] > 0.33 else INK)
        breakthrough = int(np.argmax(t["best_ps"].to_numpy() > 0.1))
        ax.axvline(breakthrough - 0.5, color=INK, linewidth=1.5, linestyle="--")
        ax.text(breakthrough - 0.45, -0.75, "induction heads (PS > 0.1)", fontsize=7.5, color=INK, va="bottom")
        ax.set_xticks(range(len(t)), [r.removeprefix("step") for r in t["revision"]], fontsize=8)
        ax.set_yticks(range(len(groups)), groups, fontsize=8)
        ax.set_ylabel("salience\nscore", fontsize=9, color=INK_2)
        ax.set_title(model, fontsize=10, color=INK, loc="left", pad=14)
        ax.tick_params(colors=INK_2, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1].set_xlabel("training step (main = final, step 143000)", fontsize=9, color=INK_2)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING), ax=axes, shrink=0.6, pad=0.02)
    cbar.set_label("decrease in mean z vs score 0\n(+ = salient entity makes doc easier)", fontsize=8, color=INK_2)
    cbar.ax.tick_params(labelsize=7, colors=INK_2)
    cbar.outline.set_visible(False)
    fig.suptitle("Exp 3, all splits: salience effect over training (hatched = 95% interval includes 0)",
                 fontsize=10, color=INK, x=0.45)
    fig.savefig("figures/salience_heatmap_exp3.png", dpi=150, bbox_inches="tight")
    print("saved figures/salience_heatmap_exp3.png")


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    profile_figure()
    heatmap_figure()
