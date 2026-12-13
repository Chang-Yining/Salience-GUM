"""Compare all four prefix conditions on dev+test (main, pythia-70m / 160m / 410m):
  - orig    ("Art:")
  - aligned (" art:")
  - eos     ("<|endoftext|> art:")
  - topic   ("Topic: art:")

Reports salience scores 1–5 separately (never pooled 3–5), both `z_noword` and `nats_noword`,
within-doc SD `mean_sigma_noword`, and per-token first/continuation advantages.

Outputs:
  results/mention_control/eos_vs_topic_sent_devtest.csv
  results/mention_control/eos_vs_topic_tok_devtest.csv
  figures/eos_vs_topic_exp3.png
  figures/eos_vs_topic_by_score_exp3.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

import aligned_prefix
from aligned_prefix import doc_boot_mean, token_advantage, word_token_targets, TOKEN_SPLITS
from mention_control import entity_table, effects, same_word_advantage, word_hits, style, INK, INK_2, KEYS

MODELS = ["pythia-70m", "pythia-160m", "pythia-410m"]
REVISION = "main"
CONDITIONS = {
    "orig": "exp3",
    "aligned": "exp3_aligned",
    "eos": "exp3_eos",
    "topic": "exp3_topic",
}
SCORES = [1, 2, 3, 4, 5]
OUT = Path("results/mention_control")
FIG_SUMMARY = Path("figures/eos_vs_topic_exp3.png")
FIG_BY_SCORE = Path("figures/eos_vs_topic_by_score_exp3.png")


def load_devtest_rows(model: str, revision: str, hits: pd.DataFrame, exp_dir: str) -> pd.DataFrame:
    rows = pd.concat(
        [
            pd.read_parquet(
                f"results/{exp_dir}/{s}/{model}_{revision}.parquet",
                columns=KEYS + ["salience", "mean_surprisal"],
            )
            for s in TOKEN_SPLITS
        ],
        ignore_index=True,
    )
    rows = rows.merge(hits, on=KEYS, how="left", validate="one_to_one")
    assert rows["has_word"].notna().all(), f"{model}_{revision} ({exp_dir}): missing word hits"
    rows["r"] = rows["mean_surprisal"] - rows.groupby(["doc_id", "sent_idx"])["mean_surprisal"].transform("mean")
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    hits_all = word_hits()
    sen = pd.read_parquet("data/processed/sentences.parquet", columns=["doc_id", "sent_idx", "split"])
    devtest_keys = sen[sen["split"].isin(TOKEN_SPLITS)][["doc_id", "sent_idx"]]
    hits = hits_all.merge(devtest_keys, on=["doc_id", "sent_idx"], how="inner")

    sent_records = []
    for model in MODELS:
        for cond, exp_dir in CONDITIONS.items():
            rows = load_devtest_rows(model, REVISION, hits, exp_dir)
            ent = entity_table(rows)
            sigma_nw = ent.groupby("doc_id")["r_noword"].std().mean()
            rec = {
                "model": model,
                "revision": REVISION,
                "cond": cond,
                "mean_surprisal_all": float(rows["mean_surprisal"].mean()),
                "mean_sigma_noword": float(sigma_nw),
                **effects(ent, "z_r_all", "z_all"),
                **effects(ent, "z_r_noword", "z_noword"),
                **effects(ent, "r_all", "nats_all"),
                **effects(ent, "r_noword", "nats_noword"),
                **same_word_advantage(rows),
            }
            sent_records.append(rec)
            z_scores_str = " ".join(f"s{s}={rec[f'z_noword_{s}']:.3f}" for s in SCORES)
            n_scores_str = " ".join(f"s{s}={rec[f'nats_noword_{s}']:.4f}" for s in SCORES)
            print(
                f"[sent] {model:11} {cond:7} | sigma_nw={sigma_nw:.4f} | same_word={rec['same_word_adv']:.4f} | "
                f"mean_surp={rec['mean_surprisal_all']:.3f}",
                flush=True,
            )
            print(f"       z_noword   : {z_scores_str}", flush=True)
            print(f"       nats_noword: {n_scores_str}", flush=True)

    sent_df = pd.DataFrame(sent_records)
    sent_df.to_csv(OUT / "eos_vs_topic_sent_devtest.csv", index=False)

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    targets = word_token_targets(tok)
    aligned_prefix.CONDITIONS["eos"] = "exp3_eos"
    aligned_prefix.CONDITIONS["topic"] = "exp3_topic"

    tok_records = []
    for model in MODELS:
        for cond in CONDITIONS:
            adv = token_advantage(model, REVISION, cond, targets)
            for kind in ["first", "cont"]:
                for subset, d in [("all", adv), ("identical", adv[adv.identical])]:
                    sub = d[d.kind == kind]
                    m, lo, hi, n = doc_boot_mean(sub)
                    tok_records.append(
                        {
                            "model": model,
                            "revision": REVISION,
                            "cond": cond,
                            "kind": kind,
                            "subset": subset,
                            "adv": m,
                            "lo": lo,
                            "hi": hi,
                            "n_tokens": n,
                        }
                    )
            f_all = [r for r in tok_records[-4:] if r["kind"] == "first" and r["subset"] == "all"][0]
            c_all = [r for r in tok_records[-4:] if r["kind"] == "cont" and r["subset"] == "all"][0]
            print(
                f"[tok ] {model:11} {cond:7} | first={f_all['adv']:.3f} [{f_all['lo']:.3f}, {f_all['hi']:.3f}] | "
                f"cont={c_all['adv']:.3f} [{c_all['lo']:.3f}, {c_all['hi']:.3f}]",
                flush=True,
            )

    tok_df = pd.DataFrame(tok_records)
    tok_df.to_csv(OUT / "eos_vs_topic_tok_devtest.csv", index=False)

    # ---------- Plot 1: 4-panel summary (orig vs aligned vs eos vs topic) ----------
    colors = {"orig": "#2a78d6", "aligned": "#eb6834", "eos": "#8a63d2", "topic": "#1baf7a"}
    labels = {
        "orig": "orig (Art:)",
        "aligned": "aligned ( art:)",
        "eos": "eos (<|endoftext|> art:)",
        "topic": "topic (Topic: art:)",
    }
    cond_list = list(CONDITIONS)
    tok_first = tok_df[(tok_df.kind == "first") & (tok_df.subset == "all")]

    panels = [
        (tok_first, "adv", "lo", "hi", "A. Word's first-token advantage\n(nats, dev+test)"),
        (sent_df, "same_word_adv", "same_word_adv_lo", "same_word_adv_hi", "B. Sentence-level same-word advantage\n(nats/token, dev+test)"),
        (sent_df, "z_noword_5", "z_noword_5_lo", "z_noword_5_hi", "C. Score 5 no-word salience effect\n(decrease in z vs score 0, dev+test)"),
        (sent_df, "nats_noword_5", "nats_noword_5_lo", "nats_noword_5_hi", "D. Score 5 no-word salience effect\n(decrease in centred nats vs score 0, dev+test)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    width = 0.19
    for ax, (df, y, lo, hi, title) in zip(axes.flat, panels):
        for j, cond in enumerate(cond_list):
            g = df[df.cond == cond].set_index("model").loc[MODELS]
            x = np.arange(len(MODELS)) + (j - 1.5) * width
            ax.errorbar(
                x,
                g[y],
                yerr=[g[y] - g[lo], g[hi] - g[y]],
                fmt="o",
                color=colors[cond],
                elinewidth=1.8,
                capsize=2.5,
                markersize=6,
                markeredgecolor="white",
                label=labels[cond],
            )
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(range(len(MODELS)), [m.removeprefix("pythia-") for m in MODELS], fontsize=9)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        style(ax)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(
        "Exp 3 Attention-Sink Control (dev+test, main): orig vs aligned vs eos (<|endoftext|>) vs topic\n"
        "(+ = easier; bars = 95% doc-bootstrap CI)",
        fontsize=10.5,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG_SUMMARY, dpi=150)
    plt.close(fig)
    print(f"Saved {FIG_SUMMARY}", flush=True)

    # ---------- Plot 2: By salience score 1–5 separately (z_noword & nats_noword) ----------
    fig, axes = plt.subplots(2, len(MODELS), figsize=(12, 6.8), sharex=True, sharey="row")
    for col, model in enumerate(MODELS):
        sub = sent_df[sent_df["model"] == model].set_index("cond")
        for row, (unit, ylabel) in enumerate(
            [
                ("z_noword", "decrease in z_noword vs score 0"),
                ("nats_noword", "decrease in nats_noword vs score 0 (nats)"),
            ]
        ):
            ax = axes[row, col]
            for j, cond in enumerate(cond_list):
                r = sub.loc[cond]
                x = np.arange(len(SCORES)) + (j - 1.5) * 0.17
                y = np.array([r[f"{unit}_{s}"] for s in SCORES])
                lo = np.array([r[f"{unit}_{s}_lo"] for s in SCORES])
                hi = np.array([r[f"{unit}_{s}_hi"] for s in SCORES])
                ax.errorbar(
                    x,
                    y,
                    yerr=[y - lo, hi - y],
                    fmt="o-",
                    color=colors[cond],
                    linewidth=1.3,
                    elinewidth=1.4,
                    capsize=2,
                    markersize=4.5,
                    markeredgecolor="white",
                    label=labels[cond],
                )
            ax.axhline(0, color=INK_2, linewidth=0.8)
            if row == 0:
                ax.set_title(model, fontsize=10, color=INK)
            if row == 1:
                ax.set_xticks(range(len(SCORES)), [str(s) for s in SCORES], fontsize=9)
                ax.set_xlabel("salience score", fontsize=9, color=INK_2)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
            style(ax)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(
        "Exp 3 (dev+test, main): No-word salience effect by score 1–5 across prefix modes",
        fontsize=10.5,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG_BY_SCORE, dpi=150)
    plt.close(fig)
    print(f"Saved {FIG_BY_SCORE}", flush=True)


if __name__ == "__main__":
    main()
