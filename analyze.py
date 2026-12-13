import pandas as pd
import argparse
from pathlib import Path
import matplotlib.pyplot as plt

# Paper targets: decrease in z relative to score 0, for scores 1..5 (Fig. 4 / Fig. 2)
PAPER = {
    ("exp3", "distilgpt2"): [0.19, 0.17, 0.37, 0.48, 0.51],
    ("exp2", "distilgpt2"): [0.12, 0.08, 0.21, 0.25, 0.37],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--splits", nargs="+", choices=["dev", "test", "train"], default=["dev", "test"])
    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--revision", type=str, required=True)

    args = parser.parse_args()
    model_name = args.model.split("/")[-1]
    dfs = []
    for split in args.splits:
        df = pd.read_parquet(f"results/{args.exp}/{split}/{model_name}_{args.revision}.parquet")
        dfs.append(df)

    result_df = pd.concat(dfs, ignore_index=True)
    grouped = result_df.groupby(['doc_id', 'entity_idx', 'salience'])['mean_surprisal'].mean().reset_index()
    z_score = lambda x: (x-x.mean()) / x.std()  # pandas std: ddof=1
    grouped['z_score'] = grouped.groupby('doc_id')['mean_surprisal'].transform(z_score)
    print(grouped.groupby("doc_id")["z_score"].agg(["mean", "std"]).describe().loc[["min", "max"]])

    # Decrease relative to score 0: positive = salient entities make the doc less surprising
    mean_z = grouped.groupby('salience')['z_score'].mean()
    decrease = (mean_z[0] - mean_z).drop(0)
    n_entities = grouped['salience'].value_counts().sort_index()

    summary = pd.DataFrame({"decrease": decrease.round(3), "n_entities": n_entities.drop(0)})
    paper = PAPER.get((args.exp, model_name))
    if paper:
        summary["paper"] = paper
    print(f"score-0 entities: {n_entities[0]}")
    print(summary)

    # Horizontal bar chart like Fig. 4
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(decrease.index, decrease.values, color="#2a78d6", height=0.6, label="this replication")
    if paper:
        ax.scatter(paper, decrease.index, marker="|", s=300, color="#0b0b0b", linewidths=2, label="paper", zorder=3)
    for i, (score, value) in enumerate(decrease.items()):
        right_edge = max(value, paper[i]) if paper else value  # keep the label clear of the paper tick
        ax.text(right_edge + 0.015, score, f"{value:.2f}", va="center", fontsize=9, color="#52514e")
    ax.set_yticks(decrease.index)
    ax.set_ylabel("salience score")
    ax.set_xlabel("decrease in z-scored surprisal vs. score 0")
    ax.set_title(f"{args.exp}, {model_name} ({args.revision}), {'+'.join(args.splits)}", fontsize=10)
    ax.axvline(0, color="#52514e", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    if paper:
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()

    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{args.exp}_{model_name}_{args.revision}_{'+'.join(args.splits)}.png"
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")
