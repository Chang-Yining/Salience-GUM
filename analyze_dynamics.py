"""Salience effect across Pythia checkpoints, next to loss and the prefix-matching score (PS).

Same per-checkpoint computation as analyze.py (Surp(e) -> within-doc z -> decrease vs score 0),
plus a doc-level bootstrap CI, and the phase-transition marker from prefix_matching.py.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TOKENS_PER_STEP = 1024 * 2048  # Pythia: 1024 sequences x 2048 tokens per optimizer step
PS_THRESHOLD = 0.1             # breakthrough = first checkpoint with best PS above this (Aoyama & Wilcox 2025)
N_BOOT = 1000


def step_of(revision):
    return 143000 if revision == "main" else int(revision.removeprefix("step"))


def entity_z(rows):
    """Rows (one per entity x sentence) -> one row per entity with its within-doc z-score."""
    ent = rows.groupby(["doc_id", "entity_idx", "salience"])["mean_surprisal"].mean().reset_index()
    ent["z"] = ent.groupby("doc_id")["mean_surprisal"].transform(lambda x: (x - x.mean()) / x.std())
    return ent


def decreases(ent, rng):
    """Decrease in mean z vs score 0, for each score and for scores 3-5 pooled, with 95% doc-bootstrap CIs."""
    ent = ent.assign(group=ent["salience"].astype(str))
    ent = pd.concat([ent, ent[ent["salience"] >= 3].assign(group="3-5")])
    # per-doc sums and counts, so each bootstrap replicate is just a reweighting of docs
    sums = ent.pivot_table(index="doc_id", columns="group", values="z", aggfunc="sum", fill_value=0)
    counts = ent.pivot_table(index="doc_id", columns="group", values="z", aggfunc="count", fill_value=0)
    n_docs = len(sums)
    weights = np.vstack([np.ones(n_docs), rng.multinomial(n_docs, np.full(n_docs, 1 / n_docs), size=N_BOOT)])
    mean_z = (weights @ sums.values) / (weights @ counts.values)    # (1 + N_BOOT, groups)
    dec = pd.DataFrame(mean_z[:, [sums.columns.get_loc("0")]] - mean_z, columns=sums.columns).drop(columns="0")
    lo, hi = dec.iloc[1:].quantile(0.025), dec.iloc[1:].quantile(0.975)
    return {f"dz_{g}": dec[g].iloc[0] for g in dec} | {f"dz_{g}_lo": lo[g] for g in dec} | {f"dz_{g}_hi": hi[g] for g in dec}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--splits", nargs="+", choices=["dev", "test", "train"], default=["dev", "test"])
    parser.add_argument("--revisions", nargs="+", required=True)
    args = parser.parse_args()
    model_name = args.model.split("/")[-1]
    splits = "+".join(args.splits)

    records = []
    for revision in sorted(args.revisions, key=step_of):
        rows = pd.concat([pd.read_parquet(f"results/{args.exp}/{s}/{model_name}_{revision}.parquet") for s in args.splits],
                         ignore_index=True)
        ps_path = Path(f"results/ps/{model_name}_{revision}.json")
        records.append({
            "revision": revision,
            "tokens": step_of(revision) * TOKENS_PER_STEP,
            "loss": (rows["mean_surprisal"] * rows["n_tokens"]).sum() / rows["n_tokens"].sum(),  # token-level, nats
            "best_ps": json.loads(ps_path.read_text())["best_ps"] if ps_path.exists() else np.nan,
            **decreases(entity_z(rows), np.random.default_rng(0)),
        })
    table = pd.DataFrame(records)
    breakthrough = table.loc[table["best_ps"] > PS_THRESHOLD, "tokens"].min()

    out_dir = Path("results/dynamics")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"{args.exp}_{model_name}_{splits}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table[["revision", "tokens", "loss", "best_ps", "dz_1", "dz_2", "dz_3", "dz_4", "dz_5", "dz_3-5",
                     "dz_5_lo", "dz_5_hi"]].round(3).to_string(index=False))
    print(f"PS breakthrough (best PS > {PS_THRESHOLD}): {breakthrough / 1e9:.2f}B tokens")

    # Three stacked panels sharing a log token axis; step0 (0 tokens) can't sit on a log axis, so it's left out
    plot = table[table["tokens"] > 0]
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 7), sharex=True, height_ratios=[2, 1, 1])
    for group, color, label in [("5", "#2a78d6", "score 5"), ("3-5", "#eb6834", "scores 3-5 pooled")]:
        axes[0].plot(plot["tokens"], plot[f"dz_{group}"], color=color, linewidth=2, marker="o", markersize=4, label=label)
        axes[0].fill_between(plot["tokens"], plot[f"dz_{group}_lo"], plot[f"dz_{group}_hi"], color=color, alpha=0.15, linewidth=0)
    axes[0].axhline(0, color="#52514e", linewidth=0.8)
    axes[0].set_ylabel("decrease in z vs. score 0")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].plot(plot["tokens"], plot["loss"], color="#52514e", linewidth=2, marker="o", markersize=4)
    axes[1].set_ylabel("loss (nats/token)")
    axes[2].plot(plot["tokens"], plot["best_ps"], color="#52514e", linewidth=2, marker="o", markersize=4)
    axes[2].axhline(PS_THRESHOLD, color="#52514e", linewidth=0.8, linestyle=":")
    axes[2].set_ylabel("best-head PS")
    axes[2].set_xlabel("training tokens")
    axes[2].set_xscale("log")
    for ax in axes:
        if pd.notna(breakthrough):
            ax.axvline(breakthrough, color="#52514e", linewidth=0.8, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e5e4e0", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_title(f"{args.exp}, {model_name}, {splits} (dashed: PS breakthrough)", fontsize=10)
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    out_path = Path("figures") / f"dynamics_{args.exp}_{model_name}_{splits}.png"
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")
