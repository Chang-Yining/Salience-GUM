"""BOS OOD control (Experiment 1.3): compare `orig` ("Art:"), `aligned` (" art:"), and `topic` ("Topic: art:")
on dev+test across pythia-70m, pythia-160m, and pythia-410m (main).

Tests whether the 410m reversal in first-token same-word advantage under `aligned` (1.15 vs orig 1.47 nats)
is a position-0 leading-space BOS OOD artifact, and whether `topic` preserves the no-word salience gain.

Outputs:
  results/mention_control/topic_bos_check_sent_devtest.csv
  results/mention_control/topic_bos_check_tok_devtest.csv
  figures/topic_bos_check_exp3.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

from aligned_prefix import doc_boot_mean, token_advantage, word_token_targets, TOKEN_SPLITS
from mention_control import entity_table, effects, same_word_advantage, word_hits, style, INK, INK_2, KEYS

MODELS = ["pythia-70m", "pythia-160m", "pythia-410m"]
REVISION = "main"
CONDITIONS = {
    "orig": "exp3",
    "aligned": "exp3_aligned",
    "topic": "exp3_topic",
}
OUT = Path("results/mention_control")
FIG_PATH = Path("figures/topic_bos_check_exp3.png")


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
            rec = {
                "model": model,
                "revision": REVISION,
                "cond": cond,
                "mean_surprisal_all": float(rows["mean_surprisal"].mean()),
                **effects(ent, "z_r_all", "z_all"),
                **effects(ent, "z_r_noword", "z_noword"),
                **effects(ent, "r_all", "nats_all"),
                **effects(ent, "r_noword", "nats_noword"),
                **same_word_advantage(rows),
            }
            sent_records.append(rec)
            print(
                f"[sent dev+test] {model:11} {cond:7} | "
                f"z_all 3-5={rec['z_all_3-5']:.3f} [{rec['z_all_3-5_lo']:.3f}, {rec['z_all_3-5_hi']:.3f}] | "
                f"z_noword 3-5={rec['z_noword_3-5']:.3f} [{rec['z_noword_3-5_lo']:.3f}, {rec['z_noword_3-5_hi']:.3f}] | "
                f"same_word_adv={rec['same_word_adv']:.4f} | mean_surp={rec['mean_surprisal_all']:.3f}",
                flush=True,
            )

    sent_df = pd.DataFrame(sent_records)
    sent_df.to_csv(OUT / "topic_bos_check_sent_devtest.csv", index=False)

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    targets = word_token_targets(tok)

    # Temporarily register "topic" in aligned_prefix.CONDITIONS so token_advantage() finds results/exp3_topic
    import aligned_prefix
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
                f"[tok  dev+test] {model:11} {cond:7} | "
                f"first={f_all['adv']:.3f} [{f_all['lo']:.3f}, {f_all['hi']:.3f}] | "
                f"cont={c_all['adv']:.3f} [{c_all['lo']:.3f}, {c_all['hi']:.3f}]",
                flush=True,
            )

    tok_df = pd.DataFrame(tok_records)
    tok_df.to_csv(OUT / "topic_bos_check_tok_devtest.csv", index=False)

    # ---------- Plot ----------
    colors = {"orig": "#2a78d6", "aligned": "#eb6834", "topic": "#1baf7a"}
    labels = {"orig": "orig (Art:)", "aligned": "aligned ( art:)", "topic": "topic (Topic: art:)"}
    cond_list = list(CONDITIONS)

    tok_first = tok_df[(tok_df.kind == "first") & (tok_df.subset == "all")]
    tok_cont = tok_df[(tok_df.kind == "cont") & (tok_df.subset == "all")]
    panels = [
        (tok_first, "adv", "lo", "hi", "A. Word's first-token advantage\n(nats, dev+test)"),
        (tok_cont, "adv", "lo", "hi", "B. Word's continuation-token advantage\n(nats, dev+test, multi-token)"),
        (sent_df, "same_word_adv", "same_word_adv_lo", "same_word_adv_hi", "C. Sentence-level same-word advantage\n(nats/token, dev+test)"),
        (sent_df, "z_noword_3-5", "z_noword_3-5_lo", "z_noword_3-5_hi", "D. No-word salience effect (scores 3-5)\n(decrease in mean z vs score 0, dev+test)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    width = 0.24
    for ax, (df, y, lo, hi, title) in zip(axes.flat, panels):
        for j, cond in enumerate(cond_list):
            g = df[df.cond == cond].set_index("model").loc[MODELS]
            x = np.arange(len(MODELS)) + (j - 1) * width
            ax.errorbar(
                x,
                g[y],
                yerr=[g[y] - g[lo], g[hi] - g[y]],
                fmt="o",
                color=colors[cond],
                elinewidth=2,
                capsize=3,
                markersize=6.5,
                markeredgecolor="white",
                label=labels[cond],
            )
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(range(len(MODELS)), [m.removeprefix("pythia-") for m in MODELS], fontsize=9)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        style(ax)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(
        "Exp 3 BOS-OOD test (dev+test, main): orig (Art:) vs aligned ( art:) vs topic (Topic: art:)\n"
        "(+ = easier; error bars = 95% doc-bootstrap CI)",
        fontsize=10.5,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG_PATH, dpi=150)
    print(f"Saved {FIG_PATH}", flush=True)


if __name__ == "__main__":
    main()
