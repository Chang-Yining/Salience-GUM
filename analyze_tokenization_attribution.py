"""Tokenization attribution analysis for Exp 3 (Experiment 1.1 & 1.2).

Decomposes why prefix alignment (`orig` -> `aligned` / `topic` / `space` / `case`) increases
the non-lexical salience effect (`no-word`) across salience scores 1–5 separately (never pooled):
  - Primary split: `dev+test` (64 docs, 100% human-annotated salience scores)
  - Replication split: `train` (191 docs, 1 human + 4 model summaries)

Two orthogonal attribution axes:
  1. Morphological / casing class (`morph_class`):
       - `lower`:         form == form.lower() (alphabetic), e.g. "discrimination" vs orig "Discrimination"
       - `title`:         form == prefix (alphabetic), e.g. "America" (casing unchanged; only space changes)
       - `acronym_mixed`: alphabetic, form != form.lower() and form != prefix, e.g. "US" -> "Us", "CFG" -> "Cfg"
       - `non_alpha`:     no alphabetic characters (e.g. numbers/symbols)
  2. BPE fragmentation transition (`bpe_trans`) from orig `tok(prefix)` to aligned `tok(" " + form)`:
       - `1->1`, `>1->1`, `>1-> >1`, `1-> >1`

Outputs:
  results/mention_control/tok_attr_composition.csv
  results/mention_control/tok_attr_decomposition.csv
  results/mention_control/tok_attr_within_stratum.csv
  results/mention_control/tok_attr_regression.csv
  figures/tokenization_attribution_devtest.png
  figures/tokenization_attribution_train_replication.png
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from transformers import AutoTokenizer

from mention_control import KEYS, ENT_KEYS, N_BOOT, style, INK, INK_2, GRID, word_hits

MODELS = ["pythia-70m", "pythia-160m", "pythia-410m"]
REVISION = "main"
COND_DIRS = {
    "orig": "exp3",
    "space": "exp3_space",
    "case": "exp3_case",
    "aligned": "exp3_aligned",
    "topic": "exp3_topic",
}
SPLIT_GROUPS = {
    "dev+test": ["dev", "test"],
    "train": ["train"],
}
SCORES = [1, 2, 3, 4, 5]
MORPH_ORDER = ["lower", "title", "acronym_mixed", "non_alpha"]
BPE_ORDER = ["1->1", ">1->1", ">1-> >1", "1-> >1"]

OUT = Path("results/mention_control")
FIG_DIR = Path("figures")


def classify_morph(prefix: str, form: str) -> str:
    if not any(c.isalpha() for c in form):
        return "non_alpha"
    if form == form.lower():
        return "lower"
    if form == prefix:
        return "title"
    return "acronym_mixed"


def classify_bpe(k_orig: int, k_aligned: int) -> str:
    a = "1" if k_orig == 1 else ">1"
    b = "1" if k_aligned == 1 else ">1"
    return f"{a}->{b}" if b == "1" else f"{a}-> >1"


def build_entity_metadata() -> pd.DataFrame:
    ent = pd.read_parquet("data/processed/entities.parquet", filters=[("exp", "==", "exp3")])
    forms = pd.read_parquet("data/processed/exp3_forms.parquet", columns=["doc_id", "entity_idx", "form", "n_variants"])
    sen = pd.read_parquet("data/processed/sentences.parquet", columns=["doc_id", "split"]).drop_duplicates()

    meta = ent.merge(forms, on=["doc_id", "entity_idx"], how="left", validate="one_to_one")
    meta = meta.merge(sen, on="doc_id", how="left", validate="many_to_one")
    assert meta["form"].notna().all() and meta["split"].notna().all(), "Missing form or split in entity metadata"

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    k_orig = [len(tok(p, add_special_tokens=False).input_ids) for p in meta["prefix"]]
    k_aligned = [len(tok(" " + f, add_special_tokens=False).input_ids) for f in meta["form"]]
    meta["k_orig"] = k_orig
    meta["k_aligned"] = k_aligned
    meta["delta_k"] = meta["k_orig"] - meta["k_aligned"]
    meta["morph_class"] = [classify_morph(p, f) for p, f in zip(meta["prefix"], meta["form"])]
    meta["bpe_trans"] = [classify_bpe(a, b) for a, b in zip(meta["k_orig"], meta["k_aligned"])]
    return meta


def has_condition(model: str, cond: str, splits: list[str]) -> bool:
    exp_dir = COND_DIRS[cond]
    return all(Path(f"results/{exp_dir}/{s}/{model}_{REVISION}.parquet").exists() for s in splits)


def load_entity_noword(model: str, cond: str, splits: list[str], hits_sub: pd.DataFrame) -> pd.DataFrame:
    exp_dir = COND_DIRS[cond]
    rows = pd.concat(
        [
            pd.read_parquet(
                f"results/{exp_dir}/{s}/{model}_{REVISION}.parquet",
                columns=KEYS + ["salience", "mean_surprisal"],
            )
            for s in splits
        ],
        ignore_index=True,
    )
    rows = rows.merge(hits_sub, on=KEYS, how="left", validate="one_to_one")
    assert len(rows) == len(hits_sub) and rows["has_word"].notna().all(), f"{model} {cond} {splits}: hits mismatch"

    rows["r"] = rows["mean_surprisal"] - rows.groupby(["doc_id", "sent_idx"])["mean_surprisal"].transform("mean")
    ent_all = rows.groupby(ENT_KEYS)["r"].mean().rename("r_all").reset_index()
    ent_nw = rows[~rows["has_word"]].groupby(ENT_KEYS)["r"].mean().rename("r_noword").reset_index()
    ent = ent_all.merge(ent_nw, on=ENT_KEYS, how="left", validate="one_to_one")
    zscore = lambda x: (x - x.mean()) / x.std()
    ent["z_all"] = ent.groupby("doc_id")["r_all"].transform(zscore)
    ent["z_noword"] = ent.groupby("doc_id")["r_noword"].transform(zscore)
    return ent


def doc_bootstrap_weights(n_docs: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n_docs), rng.multinomial(n_docs, np.full(n_docs, 1 / n_docs), size=N_BOOT)])


def decompose_axis(
    df: pd.DataFrame,
    axis: str,
    categories: list[str],
    val_orig: str,
    val_tgt: str,
    weights: np.ndarray,
    docs: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    """Exact additive decomposition of ΔE(s) = E_tgt(s) - E_orig(s) across strata for each score s in 1..5.

    g(e) = y_orig(e) - y_tgt(e) (+ = target lowers surprisal / z-score relative to orig).
    Total ΔE(s) = mean(g | sal=s) - mean(g | sal=0)
                = sum_m [ p_s(m) * mean(g | sal=s, m) - p_0(m) * mean(g | sal=0, m) ].
    """
    d = df.dropna(subset=[val_orig, val_tgt]).copy()
    d["g"] = d[val_orig] - d[val_tgt]

    # Per-doc counts & sums for salience 0 and each s in 1..5
    sal_counts = d.pivot_table(index="doc_id", columns="salience", values="g", aggfunc="count", fill_value=0).reindex(docs, fill_value=0)
    sal_sums = d.pivot_table(index="doc_id", columns="salience", values="g", aggfunc="sum", fill_value=0).reindex(docs, fill_value=0)

    # Total ΔE(s) across all strata (point + bootstrap)
    tot_mean = {}
    for s in [0] + SCORES:
        tot_mean[s] = (weights @ sal_sums[s].to_numpy()) / (weights @ sal_counts[s].to_numpy())

    decomp_rows = []
    within_rows = []

    for s in SCORES:
        total_dE = tot_mean[s] - tot_mean[0]  # (1 + N_BOOT,)
        # Also compute baseline orig & target effects E_orig(s), E_tgt(s)
        orig_sums = d.pivot_table(index="doc_id", columns="salience", values=val_orig, aggfunc="sum", fill_value=0).reindex(docs, fill_value=0)
        tgt_sums = d.pivot_table(index="doc_id", columns="salience", values=val_tgt, aggfunc="sum", fill_value=0).reindex(docs, fill_value=0)
        E_orig = (weights @ orig_sums[0].to_numpy()) / (weights @ sal_counts[0].to_numpy()) - (weights @ orig_sums[s].to_numpy()) / (weights @ sal_counts[s].to_numpy())
        E_tgt = (weights @ tgt_sums[0].to_numpy()) / (weights @ sal_counts[0].to_numpy()) - (weights @ tgt_sums[s].to_numpy()) / (weights @ sal_counts[s].to_numpy())
        assert abs((E_tgt[0] - E_orig[0]) - total_dE[0]) < 1e-10, "Identity check failed for total ΔE"

        sum_contrib_point = 0.0
        for m in categories:
            dm = d[d[axis] == m]
            mc = dm.pivot_table(index="doc_id", columns="salience", values="g", aggfunc="count", fill_value=0).reindex(index=docs, columns=[0, s], fill_value=0)
            ms = dm.pivot_table(index="doc_id", columns="salience", values="g", aggfunc="sum", fill_value=0).reindex(index=docs, columns=[0, s], fill_value=0)

            n_s_m = int(mc[s].sum())
            n_0_m = int(mc[0].sum())
            p_s_m = n_s_m / int(sal_counts[s].sum())
            p_0_m = n_0_m / int(sal_counts[0].sum())

            # Weighted contribution C_m(s) = (sum_{sal=s, m} g) / N_s - (sum_{sal=0, m} g) / N_0
            term_s = (weights @ ms[s].to_numpy()) / (weights @ sal_counts[s].to_numpy())
            term_0 = (weights @ ms[0].to_numpy()) / (weights @ sal_counts[0].to_numpy())
            contrib = term_s - term_0
            sum_contrib_point += contrib[0]

            decomp_rows.append(
                {
                    "axis": axis,
                    "stratum": m,
                    "salience": s,
                    "n_sal": n_s_m,
                    "n_0": n_0_m,
                    "p_sal": p_s_m,
                    "p_0": p_0_m,
                    "E_orig": E_orig[0],
                    "E_tgt": E_tgt[0],
                    "total_dE": total_dE[0],
                    "total_dE_lo": np.quantile(total_dE[1:], 0.025),
                    "total_dE_hi": np.quantile(total_dE[1:], 0.975),
                    "contrib": contrib[0],
                    "contrib_lo": np.quantile(contrib[1:], 0.025),
                    "contrib_hi": np.quantile(contrib[1:], 0.975),
                    "pct_of_total": (contrib[0] / total_dE[0] * 100.0) if abs(total_dE[0]) > 1e-9 else np.nan,
                }
            )

            # Within-stratum mean gain & within-stratum salience-gap shift (mean(g|s,m) - mean(g|0,m))
            if n_s_m >= 3 and n_0_m >= 3:
                cnt_s_b = weights @ mc[s].to_numpy()
                cnt_0_b = weights @ mc[0].to_numpy()
                valid = (cnt_s_b > 0) & (cnt_0_b > 0)
                g_s_b = np.where(valid, (weights @ ms[s].to_numpy()) / np.where(cnt_s_b > 0, cnt_s_b, 1), np.nan)
                g_0_b = np.where(valid, (weights @ ms[0].to_numpy()) / np.where(cnt_0_b > 0, cnt_0_b, 1), np.nan)
                w_dE = g_s_b - g_0_b
                within_rows.append(
                    {
                        "axis": axis,
                        "stratum": m,
                        "salience": s,
                        "n_sal": n_s_m,
                        "n_0": n_0_m,
                        "mean_g_sal": g_s_b[0],
                        "mean_g_0": g_0_b[0],
                        "within_dE": w_dE[0],
                        "within_dE_lo": np.nanquantile(w_dE[1:], 0.025),
                        "within_dE_hi": np.nanquantile(w_dE[1:], 0.975),
                    }
                )

        assert abs(sum_contrib_point - total_dE[0]) < 1e-10, f"Decomposition sum mismatch: {sum_contrib_point} vs {total_dE[0]}"

    return decomp_rows, within_rows


def run_regression(df: pd.DataFrame, val_orig: str, val_tgt: str) -> list[dict]:
    """Cross-controlled OLS with document-clustered SEs:
    g(e) = y_orig(e) - y_tgt(e) ~ C(salience) + C(morph_class) + C(bpe_trans)
    and separate salience-specific models on {0, k} with interactions for k in 1..5.
    """
    d = df.dropna(subset=[val_orig, val_tgt]).copy()
    d["g"] = d[val_orig] - d[val_tgt]
    groups = pd.factorize(d["doc_id"])[0]
    out = []

    formula_main = (
        "g ~ C(salience, Treatment(0)) "
        "+ C(morph_class, Treatment('lower')) "
        "+ C(bpe_trans, Treatment('1->1'))"
    )
    fit = smf.ols(formula_main, d).fit(cov_type="cluster", cov_kwds={"groups": groups})
    ci = fit.conf_int()
    for term in fit.params.index:
        out.append(
            {
                "spec": "additive_all_scores",
                "term": term,
                "coef": fit.params[term],
                "se": fit.bse[term],
                "lo": ci.loc[term, 0],
                "hi": ci.loc[term, 1],
                "p": fit.pvalues[term],
            }
        )

    # Also test interaction: does salience k's extra gain differ across morph_class and bpe_trans?
    formula_inter = (
        "g ~ C(salience, Treatment(0)) * C(morph_class, Treatment('lower')) "
        "+ C(salience, Treatment(0)) * C(bpe_trans, Treatment('1->1'))"
    )
    fit2 = smf.ols(formula_inter, d).fit(cov_type="cluster", cov_kwds={"groups": groups})
    ci2 = fit2.conf_int()
    for term in fit2.params.index:
        if ":" in term or term.startswith("C(salience"):
            out.append(
                {
                    "spec": "interaction_all_scores",
                    "term": term,
                    "coef": fit2.params[term],
                    "se": fit2.bse[term],
                    "lo": ci2.loc[term, 0],
                    "hi": ci2.loc[term, 1],
                    "p": fit2.pvalues[term],
                }
            )
    return out


def plot_decomposition(decomp: pd.DataFrame, split_label: str, cond: str, out_path: Path) -> None:
    """Stacked bar chart of exact additive contributions C_m(s) to Δz_noword(s) for salience 1–5."""
    sub = decomp[(decomp["split_group"] == split_label) & (decomp["target_cond"] == cond) & (decomp["metric"] == "z_noword")]
    if sub.empty:
        return

    morph_colors = {"lower": "#2a78d6", "title": "#1baf7a", "acronym_mixed": "#eb6834", "non_alpha": "#9b9890"}
    morph_labels = {"lower": "lower (art)", "title": "title (America)", "acronym_mixed": "acronym/mixed (US, CFG)", "non_alpha": "non-alpha"}
    bpe_colors = {"1->1": "#2a78d6", ">1->1": "#eb6834", ">1-> >1": "#8a63d2", "1-> >1": "#9b9890"}
    bpe_labels = {"1->1": "1 → 1 (same count)", ">1->1": ">1 → 1 (merged to 1)", ">1-> >1": ">1 → >1 (still multi)", "1-> >1": "1 → >1"}

    fig, axes = plt.subplots(2, len(MODELS), figsize=(12.2, 7.2), sharey="row")
    x = np.arange(len(SCORES))

    for col, model in enumerate(MODELS):
        for row, (axis, order, cmap, lmap, row_title) in enumerate(
            [
                ("morph_class", MORPH_ORDER, morph_colors, morph_labels, "Morphological class contribution\nto Δz_noword (orig → " + cond + ")"),
                ("bpe_trans", BPE_ORDER, bpe_colors, bpe_labels, "BPE fragmentation contribution\nto Δz_noword (orig → " + cond + ")"),
            ]
        ):
            ax = axes[row, col]
            g = sub[(sub["model"] == model) & (sub["axis"] == axis)]
            pos_bottom = np.zeros(len(SCORES))
            neg_bottom = np.zeros(len(SCORES))
            for m in order:
                vals = np.array([g[(g["stratum"] == m) & (g["salience"] == s)]["contrib"].iloc[0] for s in SCORES])
                bottoms = np.where(vals >= 0, pos_bottom, neg_bottom)
                ax.bar(x, vals, bottom=bottoms, width=0.58, color=cmap[m], label=lmap[m], edgecolor="white", linewidth=0.5)
                pos_bottom = np.where(vals >= 0, pos_bottom + vals, pos_bottom)
                neg_bottom = np.where(vals < 0, neg_bottom + vals, neg_bottom)

            # Overlay net total Δz_noword(s) with 95% doc-bootstrap CI
            tot = g.drop_duplicates("salience").set_index("salience").loc[SCORES]
            y_tot = tot["total_dE"].to_numpy()
            ax.errorbar(
                x,
                y_tot,
                yerr=[y_tot - tot["total_dE_lo"].to_numpy(), tot["total_dE_hi"].to_numpy() - y_tot],
                fmt="D",
                color=INK,
                ecolor=INK,
                elinewidth=1.4,
                capsize=3,
                markersize=4.5,
                zorder=5,
                label="Net total Δz (95% CI)" if col == 0 else None,
            )
            ax.axhline(0, color=INK_2, linewidth=0.8)
            ax.set_xticks(x, [str(s) for s in SCORES], fontsize=9)
            if row == 0:
                ax.set_title(model, fontsize=10, color=INK)
            if row == 1:
                ax.set_xlabel("salience score", fontsize=9, color=INK_2)
            if col == 0:
                ax.set_ylabel(row_title, fontsize=9, color=INK_2)
            style(ax)

    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=5, frameon=False, fontsize=8.5)
    fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle(
        f"Exp 3 ({split_label}, main): Exact additive attribution of no-word salience gain (orig → {cond}) by salience score 1–5",
        fontsize=10.5,
        color=INK,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.90))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    meta = build_entity_metadata()
    hits_all = word_hits()
    sen = pd.read_parquet("data/processed/sentences.parquet", columns=["doc_id", "sent_idx", "split"])

    # Print sanity examples for every morphological class and BPE transition
    print("=== Morphological class examples (all splits) ===", flush=True)
    for mc in MORPH_ORDER:
        sub = meta[meta["morph_class"] == mc]
        ex = sub[["prefix", "form", "k_orig", "k_aligned"]].drop_duplicates().head(8).values.tolist()
        print(f"  {mc:14}: n={len(sub):5,} ({len(sub)/len(meta):.1%}) | examples={ex}", flush=True)

    print("\n=== BPE transition examples (all splits) ===", flush=True)
    for bt in BPE_ORDER:
        sub = meta[meta["bpe_trans"] == bt]
        ex = sub[["prefix", "form", "k_orig", "k_aligned"]].drop_duplicates().head(8).values.tolist()
        print(f"  {bt:10}: n={len(sub):5,} ({len(sub)/len(meta):.1%}) | examples={ex}", flush=True)

    # Composition table by split_group x salience (0..5)
    comp_rows = []
    for sg, splits in SPLIT_GROUPS.items():
        ms = meta[meta["split"].isin(splits)]
        for axis, order in [("morph_class", MORPH_ORDER), ("bpe_trans", BPE_ORDER)]:
            for s in [0] + SCORES:
                ss = ms[ms["salience"] == s]
                n_tot = len(ss)
                for m in order:
                    n_m = int((ss[axis] == m).sum())
                    comp_rows.append(
                        {"split_group": sg, "axis": axis, "salience": s, "stratum": m, "n": n_m, "n_total": n_tot, "share": n_m / n_tot}
                    )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT / "tok_attr_composition.csv", index=False)

    print("\n=== Composition on dev+test (human salience): share by salience score ===", flush=True)
    for axis, order in [("morph_class", MORPH_ORDER), ("bpe_trans", BPE_ORDER)]:
        piv = comp_df[(comp_df["split_group"] == "dev+test") & (comp_df["axis"] == axis)].pivot(
            index="salience", columns="stratum", values="share"
        )[order]
        print(f"\n[{axis}] (dev+test)\n{(piv * 100).round(1).to_string()}", flush=True)

    decomp_all, within_all, reg_all = [], [], []

    for sg, splits in SPLIT_GROUPS.items():
        sen_keys = sen[sen["split"].isin(splits)][["doc_id", "sent_idx"]]
        hits_sub = hits_all.merge(sen_keys, on=["doc_id", "sent_idx"], how="inner")
        meta_sub = meta[meta["split"].isin(splits)][
            ["doc_id", "entity_idx", "salience", "prefix", "form", "morph_class", "bpe_trans", "k_orig", "k_aligned", "delta_k"]
        ]
        docs = np.sort(meta_sub["doc_id"].unique())
        weights = doc_bootstrap_weights(len(docs), seed=0)

        for model in MODELS:
            ent_orig = load_entity_noword(model, "orig", splits, hits_sub)
            base = meta_sub.merge(
                ent_orig[["doc_id", "entity_idx", "r_noword", "z_noword"]].rename(
                    columns={"r_noword": "r_orig", "z_noword": "z_orig"}
                ),
                on=["doc_id", "entity_idx"],
                how="left",
                validate="one_to_one",
            )
            assert base["r_orig"].notna().all()

            for cond in ["aligned", "topic", "space", "case"]:
                if not has_condition(model, cond, splits):
                    continue
                ent_tgt = load_entity_noword(model, cond, splits, hits_sub)
                merged = base.merge(
                    ent_tgt[["doc_id", "entity_idx", "r_noword", "z_noword"]].rename(
                        columns={"r_noword": "r_tgt", "z_noword": "z_tgt"}
                    ),
                    on=["doc_id", "entity_idx"],
                    how="left",
                    validate="one_to_one",
                )
                assert merged["r_tgt"].notna().all()

                for metric, c_orig, c_tgt in [("z_noword", "z_orig", "z_tgt"), ("nats_noword", "r_orig", "r_tgt")]:
                    for axis, order in [("morph_class", MORPH_ORDER), ("bpe_trans", BPE_ORDER)]:
                        d_rows, w_rows = decompose_axis(merged, axis, order, c_orig, c_tgt, weights, docs)
                        for r in d_rows:
                            decomp_all.append({"split_group": sg, "model": model, "target_cond": cond, "metric": metric, **r})
                        for r in w_rows:
                            within_all.append({"split_group": sg, "model": model, "target_cond": cond, "metric": metric, **r})

                    if cond in ("aligned", "topic"):
                        r_rows = run_regression(merged, c_orig, c_tgt)
                        for r in r_rows:
                            reg_all.append({"split_group": sg, "model": model, "target_cond": cond, "metric": metric, **r})

                print(f"[done] {sg:8} | {model:11} | orig -> {cond}", flush=True)

    decomp_df = pd.DataFrame(decomp_all)
    within_df = pd.DataFrame(within_all)
    reg_df = pd.DataFrame(reg_all)

    decomp_df.to_csv(OUT / "tok_attr_decomposition.csv", index=False)
    within_df.to_csv(OUT / "tok_attr_within_stratum.csv", index=False)
    reg_df.to_csv(OUT / "tok_attr_regression.csv", index=False)

    # Plots: primary dev+test (aligned & topic) + replication train (aligned)
    plot_decomposition(decomp_df, "dev+test", "aligned", FIG_DIR / "tokenization_attribution_devtest_aligned.png")
    plot_decomposition(decomp_df, "dev+test", "topic", FIG_DIR / "tokenization_attribution_devtest_topic.png")
    plot_decomposition(decomp_df, "train", "aligned", FIG_DIR / "tokenization_attribution_train_aligned.png")

    # Concise console summary for dev+test (primary) and train (replication)
    for sg, cond in [("dev+test", "aligned"), ("dev+test", "topic"), ("train", "aligned")]:
        print(f"\n================ {sg} | orig -> {cond} | z_noword ================", flush=True)
        sub = decomp_df[(decomp_df["split_group"] == sg) & (decomp_df["target_cond"] == cond) & (decomp_df["metric"] == "z_noword")]
        for model in MODELS:
            print(f"\n--- {model} ---", flush=True)
            for axis, order in [("morph_class", MORPH_ORDER), ("bpe_trans", BPE_ORDER)]:
                g = sub[(sub["model"] == model) & (sub["axis"] == axis)]
                piv = g.pivot(index="salience", columns="stratum", values="contrib")[order]
                tot = g.drop_duplicates("salience").set_index("salience").loc[SCORES, ["E_orig", "E_tgt", "total_dE"]]
                out_tbl = pd.concat([tot, piv], axis=1)
                print(f"[{axis}]\n{out_tbl.round(3).to_string()}", flush=True)


if __name__ == "__main__":
    main()
