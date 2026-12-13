"""Lexical-repetition control for Exp 3: does the salience effect survive in sentences that do NOT
contain the entity's own word?

A. Word hits: for every (entity, sentence), does the head noun occur in the sentence as a whole word,
   case-insensitive (the authors' prefixes are str.capitalize()d, so case must be ignored)?
   Cached in data/processed/exp3_word_hits.parquet.
B. Sentence-centred effects. r(e, s) = surprisal(e, s) - mean over entities of surprisal(., s), in nats.
   Removing a sentence's difficulty lets each entity average over a different subset of sentences
   without bias. Effects (mean of score 0 minus mean of score k; + = salient makes the doc easier):
     all sentences vs only sentences without the entity's word; in z units and in nats.
   Check: with all sentences, z of the centred scores equals the original z.
C. Regression (final models): z ~ C(salience) [+ frac], SEs clustered by document.
D. Same-word advantage: -mean r(e, s) over rows whose sentence contains e's word (nats; + = easier).

Outputs: results/mention_control/*.csv, figures/mention_control_{final,dynamics}_exp3.png
"""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from analyze_dynamics import decreases, step_of, TOKENS_PER_STEP, PS_THRESHOLD

SPLITS = ["dev", "test", "train"]
KEYS = ["doc_id", "entity_idx", "sent_idx"]
ENT_KEYS = ["doc_id", "entity_idx", "salience"]
FINAL_MODELS = ["distilgpt2", "pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b", "pythia-1.4b"]
CHECKPOINTS = {
    "pythia-70m": ["step0", "step64", "step128", "step256", "step512", "step1000", "step2000", "step3000",
                   "step5000", "step8000", "step16000", "step33000", "step66000", "step100000", "main"],
    "pythia-160m": ["step128", "step256", "step512", "step1000", "step2000", "step4000", "step16000", "step66000", "main"],
    "pythia-410m": ["step128", "step256", "step512", "step1000", "step2000", "step4000", "step16000", "step66000", "main"],
}
HITS_PATH = Path("data/processed/exp3_word_hits.parquet")
OUT = Path("results/mention_control")
N_BOOT = 1000
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
ALL_COLOR, NOWORD_COLOR = "#2a78d6", "#eb6834"


# ---------- A. word hits ----------
def word_hits():
    if HITS_PATH.exists():
        return pd.read_parquet(HITS_PATH)
    ent = pd.read_parquet("data/processed/entities.parquet", filters=[("exp", "==", "exp3")])
    sen = pd.read_parquet("data/processed/sentences.parquet")
    rows = ent.merge(sen, on="doc_id")
    # whole word = not preceded/followed by a word character; unlike \b this also works for "Mr." or "U.s."
    patterns = {p: re.compile(r"(?<!\w)" + re.escape(p) + r"(?!\w)", flags=re.I) for p in rows["prefix"].unique()}
    rows["has_word"] = [patterns[p].search(s) is not None for p, s in zip(rows["prefix"], rows["sentence"])]
    hits = rows[KEYS + ["has_word"]]
    hits.to_parquet(HITS_PATH, index=False)
    return hits


def entity_word_frac(hits):
    ent = pd.read_parquet("data/processed/entities.parquet", filters=[("exp", "==", "exp3")])
    per = hits.groupby(["doc_id", "entity_idx"])["has_word"].agg(n_hits="sum", n_sents="size").reset_index()
    per["frac"] = per["n_hits"] / per["n_sents"]
    per = per.merge(ent[["doc_id", "entity_idx", "salience", "prefix"]], on=["doc_id", "entity_idx"])
    print(f"[A] rows with the entity's word: {hits['has_word'].sum():,} of {len(hits):,} "
          f"({hits['has_word'].mean():.1%})")
    print("[A] mean share of sentences containing the entity's word, by salience score:")
    print(per.groupby("salience")["frac"].mean().map("{:.1%}".format).to_string())
    zero = per[per["n_hits"] == 0]
    print(f"[A] entities whose word never occurs in their document: {len(zero)}; examples: "
          f"{zero['prefix'].head(15).tolist()}")
    print(f"[A] entities whose word occurs in every sentence: {(per['n_hits'] == per['n_sents']).sum()}")
    return per


# ---------- B / D. per checkpoint ----------
def load_rows(model, revision, hits, exp_dir="exp3"):
    rows = pd.concat([pd.read_parquet(f"results/{exp_dir}/{s}/{model}_{revision}.parquet",
                                      columns=KEYS + ["salience", "mean_surprisal"]) for s in SPLITS],
                     ignore_index=True)
    rows = rows.merge(hits, on=KEYS, how="left", validate="one_to_one")
    assert len(rows) == len(hits) and rows["has_word"].notna().all(), f"{model}_{revision}: rows do not match hits"
    # sentence-centred surprisal: subtract the mean over all entities paired with the same sentence
    rows["r"] = rows["mean_surprisal"] - rows.groupby(["doc_id", "sent_idx"])["mean_surprisal"].transform("mean")
    return rows


def entity_table(rows):
    ent = rows.groupby(ENT_KEYS).agg(surp=("mean_surprisal", "mean"), r_all=("r", "mean")).reset_index()
    noword = rows[~rows["has_word"]].groupby(ENT_KEYS)["r"].mean().rename("r_noword").reset_index()
    ent = ent.merge(noword, on=ENT_KEYS, how="left")
    zscore = lambda x: (x - x.mean()) / x.std()
    for col in ["surp", "r_all", "r_noword"]:
        ent["z_" + col] = ent.groupby("doc_id")[col].transform(zscore)
    return ent


def effects(ent, col, label):
    """Decrease of mean `col` vs score 0 (+ = salient easier), per score and 3-5 pooled, 95% doc-bootstrap CI."""
    d = ent[["doc_id", "salience", col]].dropna().rename(columns={col: "z"})
    out = decreases(d, np.random.default_rng(0))
    return {f"{label}_{k.removeprefix('dz_')}": v for k, v in out.items()}


def same_word_advantage(rows):
    """-mean r over rows whose sentence contains the entity's word (nats), with a 95% doc-bootstrap CI."""
    docs = rows["doc_id"].unique()
    hit = rows[rows["has_word"]]
    sums = hit.groupby("doc_id")["r"].sum().reindex(docs, fill_value=0).to_numpy()
    counts = hit.groupby("doc_id")["r"].size().reindex(docs, fill_value=0).to_numpy()
    n = len(docs)
    rng = np.random.default_rng(0)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)])
    adv = -(w @ sums) / (w @ counts)
    return {"same_word_adv": adv[0], "same_word_adv_lo": np.quantile(adv[1:], 0.025),
            "same_word_adv_hi": np.quantile(adv[1:], 0.975)}


def analyse(model, revision, hits, exp_dir="exp3"):
    rows = load_rows(model, revision, hits, exp_dir)
    ent = entity_table(rows)
    max_diff = (ent["z_surp"] - ent["z_r_all"]).abs().max()
    assert max_diff < 1e-9, f"{model}_{revision}: centred z differs from original z by {max_diff}"
    ps_path = Path(f"results/ps/{model}_{revision}.json")
    record = {
        "model": model, "revision": revision, "tokens": step_of(revision) * TOKENS_PER_STEP,
        "best_ps": json.loads(ps_path.read_text())["best_ps"] if ps_path.exists() else np.nan,
        "max_z_diff_check": max_diff,
        "n_entities_without_noword_sents": int(ent["r_noword"].isna().sum()),
        **effects(ent, "z_r_all", "z_all"), **effects(ent, "z_r_noword", "z_noword"),
        **effects(ent, "r_all", "nats_all"), **effects(ent, "r_noword", "nats_noword"),
        **same_word_advantage(rows),
    }
    return record, ent


# ---------- C. regression ----------
def regression(ent, per, model):
    d = ent.merge(per[["doc_id", "entity_idx", "frac"]], on=["doc_id", "entity_idx"])
    d["frac10"] = d["frac"] * 10  # coefficient = change in z per +10 percentage points of sentences with the word
    groups = pd.factorize(d["doc_id"])[0]
    out = []
    for formula in ["z_surp ~ C(salience)", "z_surp ~ C(salience) + frac10"]:
        fit = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": groups})
        ci = fit.conf_int()
        for term in fit.params.index.drop("Intercept"):
            out.append({"model": model, "formula": formula, "term": term, "coef": fit.params[term],
                        "lo": ci.loc[term, 0], "hi": ci.loc[term, 1], "p": fit.pvalues[term]})
    return out


# ---------- figures ----------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def errorbar(ax, x, t, prefix, color, label):
    y = t[f"{prefix}_3-5"].to_numpy()
    ax.errorbar(x, y, yerr=[y - t[f"{prefix}_3-5_lo"], t[f"{prefix}_3-5_hi"] - y], fmt="o", color=color,
                ecolor=color, elinewidth=2, capsize=3, markersize=6, markeredgecolor="white", label=label)


def final_figure(table):
    t = table[table["revision"] == "main"].set_index("model").loc[FINAL_MODELS].reset_index()
    x = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, unit, ylabel in [(axes[0], "z", "decrease in mean z vs score 0"),
                             (axes[1], "nats", "decrease in mean centred surprisal\nvs score 0 (nats)")]:
        errorbar(ax, x - 0.12, t, f"{unit}_all", ALL_COLOR, "all sentences")
        errorbar(ax, x + 0.12, t, f"{unit}_noword", NOWORD_COLOR, "only sentences without the entity's word")
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(x, t["model"], rotation=20)
        ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Exp 3, all splits, salience scores 3-5 pooled: effect with and without sentences containing "
                 "the entity's word\n(+ = salient entities make the document easier; bars = 95% doc-bootstrap interval)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig("figures/mention_control_final_exp3.png", dpi=150)


def dynamics_figure(table):
    models = list(CHECKPOINTS)
    fig, axes = plt.subplots(3, len(models), figsize=(11, 8.2), sharex=True, sharey="row")
    for col, model in enumerate(models):
        t = table[table["model"] == model].sort_values("tokens")
        t = t[t["tokens"] > 0]  # step0 cannot sit on a log axis
        for row, unit in enumerate(["z", "nats"]):
            ax = axes[row, col]
            for prefix, color, label in [(f"{unit}_all", ALL_COLOR, "all sentences"),
                                         (f"{unit}_noword", NOWORD_COLOR, "without the entity's word")]:
                ax.plot(t["tokens"], t[f"{prefix}_3-5"], color=color, linewidth=2, marker="o", markersize=4, label=label)
                ax.fill_between(t["tokens"], t[f"{prefix}_3-5_lo"], t[f"{prefix}_3-5_hi"], color=color, alpha=0.15, linewidth=0)
        ax = axes[2, col]
        ax.plot(t["tokens"], t["same_word_adv"], color=INK_2, linewidth=2, marker="o", markersize=4)
        ax.fill_between(t["tokens"], t["same_word_adv_lo"], t["same_word_adv_hi"], color=INK_2, alpha=0.15, linewidth=0)
        breakthrough = t.loc[t["best_ps"] > PS_THRESHOLD, "tokens"].min()
        for ax in axes[:, col]:
            ax.axhline(0, color=INK_2, linewidth=0.8)
            if pd.notna(breakthrough):
                ax.axvline(breakthrough, color=INK, linewidth=1, linestyle="--")
            style(ax)
        axes[0, col].set_title(model, fontsize=10, color=INK)
        axes[2, col].set_xscale("log")
        axes[2, col].set_xlabel("training tokens", fontsize=9, color=INK_2)
    axes[0, 0].set_ylabel("decrease in mean z\nvs score 0 (scores 3-5)", fontsize=9, color=INK_2)
    axes[1, 0].set_ylabel("decrease in centred\nsurprisal (nats)", fontsize=9, color=INK_2)
    axes[2, 0].set_ylabel("same-word advantage\n(nats)", fontsize=9, color=INK_2)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Exp 3, all splits: salience effect with/without sentences containing the entity's word, and the "
                 "same-word advantage\n(dashed: induction heads, best PS > 0.1; bands = 95% doc-bootstrap interval)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig("figures/mention_control_dynamics_exp3.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hits = word_hits()
    per = entity_word_frac(hits)
    per.to_csv(OUT / "entity_word_frac_exp3.csv", index=False)

    runs = [(m, "main") for m in FINAL_MODELS]
    runs += [(m, r) for m, revs in CHECKPOINTS.items() for r in revs if (m, r) not in runs]
    records, reg = [], []
    for model, revision in runs:
        record, ent = analyse(model, revision, hits)
        records.append(record)
        if revision == "main" and model in FINAL_MODELS:
            reg += regression(ent, per, model)
        print(f"[B] {model}@{revision}: z 3-5 all {record['z_all_3-5']:.3f} / no-word {record['z_noword_3-5']:.3f}; "
              f"nats 3-5 all {record['nats_all_3-5']:.3f} / no-word {record['nats_noword_3-5']:.3f}; "
              f"same-word adv {record['same_word_adv']:.3f}", flush=True)
    table = pd.DataFrame(records)
    table.to_csv(OUT / "effects_exp3.csv", index=False)
    pd.DataFrame(reg).to_csv(OUT / "regression_exp3.csv", index=False)
    Path("figures").mkdir(exist_ok=True)
    final_figure(table)
    dynamics_figure(table)
    print("saved results/mention_control/*.csv, figures/mention_control_final_exp3.png, "
          "figures/mention_control_dynamics_exp3.png")
