"""Aligned-prefix condition for Exp 3: write the prefix exactly as the word appears in the text.

The authors' prefix is str.capitalize()d and has no leading space, so its tokens never equal the in-sentence
tokens ("Art" -> ['Art'] vs " art" -> ['Ġart']). Here we build, per entity, the word's most common in-text
form in its own document; run_surprisal.py --prefix_mode aligned then uses " " + form as the prefix.

  python aligned_prefix.py forms      -> data/processed/exp3_forms.parquet
  python aligned_prefix.py analyse    -> results/mention_control/aligned_*.csv,
                                         figures/aligned_vs_orig_exp3.png, figures/aligned_2x2_exp3.png
"""
import collections
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

FORMS_PATH = Path("data/processed/exp3_forms.parquet")


def word_pattern(word):
    # whole word, case-insensitive; lookarounds instead of \b so "Mr." or "U.s." also match
    return re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", flags=re.I)


def build_forms():
    ent = pd.read_parquet("data/processed/entities.parquet", filters=[("exp", "==", "exp3")])
    sen = pd.read_parquet("data/processed/sentences.parquet").sort_values(["doc_id", "sent_idx"])
    docs = sen.groupby("doc_id")["sentence"].apply(list)
    forms, n_variants = [], []
    for doc_id, prefix in zip(ent["doc_id"], ent["prefix"]):
        pat = word_pattern(prefix)
        counts = collections.Counter(m.group(0) for s in docs[doc_id] for m in pat.finditer(s))
        # most frequent spelling; ties go to the one that appears first in the document
        forms.append(counts.most_common(1)[0][0])
        n_variants.append(len(counts))
    ent["form"], ent["n_variants"] = forms, n_variants
    ent = ent[["doc_id", "entity_idx", "prefix", "form", "n_variants"]]
    ent.to_parquet(FORMS_PATH, index=False)
    print(f"{len(ent):,} entities; form == prefix: {(ent.form == ent.prefix).mean():.1%}; "
          f"more than one spelling in the document: {(ent.n_variants > 1).mean():.1%}")
    print(ent.sample(8, random_state=0).to_string(index=False))


# ---------- analysis ----------
RUNS = [(m, r) for m in ["pythia-70m", "pythia-160m"] for r in ["step256", "step512", "step1000", "step2000", "main"]]
RUNS += [("pythia-410m", "main")]
TOKEN_SPLITS = ["dev", "test"]  # per-token files exist for both prefixes only on dev+test
# prefix written as: orig = authors' "Art"; space = " Art"; case = "art"; aligned = " art" (sentence unchanged)
CONDITIONS = {"orig": "exp3", "space": "exp3_space", "case": "exp3_case", "aligned": "exp3_aligned"}


def has_run(model, revision, cond, split="train", tokens=False):
    return Path(f"results/{CONDITIONS[cond]}/{split}/{model}_{revision}{'_tokens' if tokens else ''}.parquet").exists()
OUT = Path("results/mention_control")
N_BOOT = 1000


def word_token_targets(tok):
    """Every (entity, sentence, occurrence) where the entity's word is in the sentence (dev+test), with the
    sentence-token positions of the word: its first token and its continuation tokens (multi-token words only).
    `identical` = the word's in-sentence tokens equal the aligned prefix's tokens (" " + form)."""
    forms = pd.read_parquet(FORMS_PATH)
    sen = pd.read_parquet("data/processed/sentences.parquet")
    sen = sen[sen["split"].isin(TOKEN_SPLITS)]
    hits = pd.read_parquet("data/processed/exp3_word_hits.parquet")
    hits = hits[hits["has_word"]].merge(forms, on=["doc_id", "entity_idx"]).merge(sen, on=["doc_id", "sent_idx"])
    out = []
    for r in hits.itertuples():
        text = " " + r.sentence  # exactly what run_surprisal.py scores
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        prefix_ids = tok(" " + r.form, add_special_tokens=False).input_ids
        for m in word_pattern(r.prefix).finditer(text):
            pos = [i for i, (a, b) in enumerate(enc.offset_mapping) if a < m.end() and b > m.start()]
            out.append({"doc_id": r.doc_id, "entity_idx": r.entity_idx, "sent_idx": r.sent_idx,
                        "first": pos[0], "cont": pos[1:],
                        "identical": [enc.input_ids[i] for i in pos] == prefix_ids})
    return pd.DataFrame(out)


def token_advantage(model, revision, cond, targets):
    """Per-token same-word advantage (nats): at each word token, -(surprisal under the entity's own prefix minus
    the mean surprisal of that token over all entities of the document). + = own prefix makes the token easier."""
    tok_rows = pd.concat([pd.read_parquet(f"results/{CONDITIONS[cond]}/{s}/{model}_{revision}_tokens.parquet")
                          for s in TOKEN_SPLITS], ignore_index=True)
    # check: the per-token file reproduces the stored sentence means (float16 storage -> small rounding)
    stored = pd.concat([pd.read_parquet(f"results/{CONDITIONS[cond]}/{s}/{model}_{revision}.parquet",
                                        columns=["doc_id", "entity_idx", "sent_idx", "mean_surprisal"])
                        for s in TOKEN_SPLITS], ignore_index=True)
    check = tok_rows.merge(stored, on=["doc_id", "entity_idx", "sent_idx"], validate="one_to_one")
    diff = (check["token_surprisal"].map(lambda v: v.astype(np.float64).mean()) - check["mean_surprisal"]).abs()
    assert len(check) == len(tok_rows) and diff.max() < 0.05, f"{model}@{revision} {cond}: token file mismatch {diff.max()}"
    tok_rows = tok_rows.sort_values(["doc_id", "sent_idx", "entity_idx"])
    needed = targets[["doc_id", "sent_idx"]].drop_duplicates()
    tok_rows = tok_rows.merge(needed, on=["doc_id", "sent_idx"])
    records = []
    by_sent = targets.groupby(["doc_id", "sent_idx"])
    for (doc_id, sent_idx), g in tok_rows.groupby(["doc_id", "sent_idx"], sort=False):
        mat = np.vstack(g["token_surprisal"].to_numpy()).astype(np.float64)   # (entities, sentence tokens)
        centred = mat - mat.mean(axis=0)
        row_of = {e: i for i, e in enumerate(g["entity_idx"])}
        for t in by_sent.get_group((doc_id, sent_idx)).itertuples():
            c = centred[row_of[t.entity_idx]]
            records.append({"doc_id": doc_id, "kind": "first", "identical": t.identical, "adv": -c[t.first]})
            records += [{"doc_id": doc_id, "kind": "cont", "identical": t.identical, "adv": -c[i]} for i in t.cont]
    return pd.DataFrame(records)


def doc_boot_mean(d, col="adv"):
    """Mean of `col` with a 95% interval from resampling documents."""
    sums = d.groupby("doc_id")[col].sum()
    counts = d.groupby("doc_id")[col].size()
    n = len(sums)
    w = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=N_BOOT)])
    m = (w @ sums.to_numpy()) / (w @ counts.to_numpy())
    return m[0], np.quantile(m[1:], 0.025), np.quantile(m[1:], 0.975), int(counts.sum())


def analyse_all():
    from transformers import AutoTokenizer
    from mention_control import analyse, word_hits

    hits = word_hits()
    sent_records = []
    for model, revision in RUNS:
        for cond, exp_dir in CONDITIONS.items():
            if not has_run(model, revision, cond):
                continue
            record, ent = analyse(model, revision, hits, exp_dir)
            level = pd.concat([pd.read_parquet(f"results/{exp_dir}/{s}/{model}_{revision}.parquet",
                                                columns=["salience", "mean_surprisal"]) for s in ["dev", "test", "train"]])
            record["cond"] = cond
            record["mean_surprisal_all"] = level["mean_surprisal"].mean()   # sanity: overall level, nats/token
            sent_records.append(record)
            print(f"[sent] {model}@{revision} {cond:7}: z 3-5 all {record['z_all_3-5']:.3f} "
                  f"no-word {record['z_noword_3-5']:.3f}; same-word adv {record['same_word_adv']:.3f} nats; "
                  f"mean surprisal {record['mean_surprisal_all']:.3f}", flush=True)
    sent = pd.DataFrame(sent_records)
    sent.to_csv(OUT / "aligned_effects_exp3.csv", index=False)

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")  # all Pythia sizes share one tokenizer
    targets = word_token_targets(tok)
    print(f"[tok] word occurrences on dev+test: {len(targets):,}; multi-token: {(targets.cont.map(len) > 0).mean():.1%}; "
          f"in-sentence tokens identical to aligned prefix: {targets.identical.mean():.1%}")
    tok_records = []
    for model, revision in RUNS:
        for cond in CONDITIONS:
            if not all(has_run(model, revision, cond, s, tokens=True) for s in TOKEN_SPLITS):
                continue
            adv = token_advantage(model, revision, cond, targets)
            for kind in ["first", "cont"]:
                for subset, d in [("all", adv), ("identical", adv[adv.identical])]:
                    d = d[d.kind == kind]
                    m, lo, hi, n = doc_boot_mean(d)
                    tok_records.append({"model": model, "revision": revision, "cond": cond, "kind": kind,
                                        "subset": subset, "adv": m, "lo": lo, "hi": hi, "n_tokens": n})
            first = [r for r in tok_records[-4:] if r["kind"] == "first" and r["subset"] == "all"][0]
            cont = [r for r in tok_records[-4:] if r["kind"] == "cont" and r["subset"] == "all"][0]
            print(f"[tok] {model}@{revision} {cond:7}: first-token adv {first['adv']:.3f}, "
                  f"continuation adv {cont['adv']:.3f} nats", flush=True)
    toks = pd.DataFrame(tok_records)
    toks.to_csv(OUT / "aligned_token_exp3.csv", index=False)
    figure(sent, toks)
    twobytwo_figure(sent, toks)


def twobytwo_figure(sent, toks):
    """Runs that have all four prefixes: which change (leading space, lower case) moves each measure?"""
    import matplotlib.pyplot as plt
    from mention_control import style, INK, INK_2

    conds = list(CONDITIONS)
    colors = {"orig": "#2a78d6", "space": "#1baf7a", "case": "#8a63d2", "aligned": "#eb6834"}
    labels = {"orig": "authors' (Art:)", "space": "space only ( Art:)", "case": "case only (art:)",
              "aligned": "both ( art:)"}
    full = sent.groupby(["model", "revision"])["cond"].nunique()
    from analyze_dynamics import step_of
    sizes = ["pythia-70m", "pythia-160m", "pythia-410m"]
    runs = sorted(full[full == len(conds)].index, key=lambda r: (sizes.index(r[0]), step_of(r[1])))
    tok_first = toks[(toks.kind == "first") & (toks.subset == "all")]
    panels = [
        (sent, "z_noword_3-5", "z_noword_3-5_lo", "z_noword_3-5_hi",
         "A. salience effect without the entity's word\n(decrease in mean z vs score 0, scores 3-5)"),
        (sent, "same_word_adv", "same_word_adv_lo", "same_word_adv_hi",
         "B. sentence-level same-word advantage\n(nats/token, all splits)"),
        (tok_first, "adv", "lo", "hi", "C. advantage on the word's first token\n(nats, dev+test)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    width = 0.8 / len(conds)
    for ax, (t, y, lo, hi, title) in zip(axes, panels):
        for j, cond in enumerate(conds):
            g = t[t.cond == cond].set_index(["model", "revision"]).loc[runs]
            x = np.arange(len(runs)) + (j - (len(conds) - 1) / 2) * width
            ax.errorbar(x, g[y], yerr=[g[y] - g[lo], g[hi] - g[y]], fmt="o", color=colors[cond],
                        elinewidth=2, capsize=2, markersize=6, markeredgecolor="white", label=labels[cond])
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(range(len(runs)), [f"{m.removeprefix('pythia-')}\n{r}" for m, r in runs], fontsize=8)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Exp 3: which part of the prefix matters, the leading space or the lower case? "
                 "(+ = easier; bars = 95% doc-bootstrap interval)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("figures/aligned_2x2_exp3.png", dpi=150)
    print("saved figures/aligned_2x2_exp3.png")


def figure(sent, toks):
    import matplotlib.pyplot as plt
    from analyze_dynamics import step_of, TOKENS_PER_STEP
    from mention_control import style, INK, INK_2

    colors = {"orig": "#2a78d6", "aligned": "#eb6834"}
    labels = {"orig": "authors' prefix (Art:)", "aligned": "aligned prefix ( art:)"}
    markers = {"pythia-70m": ("o", "-"), "pythia-160m": ("s", "--"), "pythia-410m": ("^", "none")}
    panels = [
        ("sent", "same_word_adv", "same_word_adv_lo", "same_word_adv_hi", None,
         "A. sentence-level same-word advantage\n(nats/token, all splits)"),
        ("sent", "z_noword_3-5", "z_noword_3-5_lo", "z_noword_3-5_hi", None,
         "B. salience effect without the entity's word\n(decrease in mean z vs score 0, scores 3-5)"),
        ("tok", "adv", "lo", "hi", "first", "C. advantage on the word's first token\n(nats, dev+test)"),
        ("tok", "adv", "lo", "hi", "cont", "D. advantage on the word's later tokens\n(nats, dev+test, multi-token words)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), sharex=True)
    for ax, (src, y, lo, hi, kind, title) in zip(axes.flat, panels):
        t = sent if src == "sent" else toks[(toks.kind == kind) & (toks.subset == "all")]
        t = t[t.cond.isin(colors)]  # this figure: authors' vs aligned only
        for (model, cond), g in t.groupby(["model", "cond"]):
            g = g.assign(tokens=g["revision"].map(step_of) * TOKENS_PER_STEP).sort_values("tokens")
            marker, ls = markers[model]
            ax.errorbar(g["tokens"], g[y], yerr=[g[y] - g[lo], g[hi] - g[y]], color=colors[cond], marker=marker,
                        linestyle=ls, linewidth=1.6, markersize=5, capsize=2, markeredgecolor="white")
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.axvline(1000 * TOKENS_PER_STEP, color=INK, linewidth=1, linestyle=":")
        ax.set_xscale("log")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("training tokens (dotted: step1000, first checkpoint with induction heads)", fontsize=8, color=INK_2)
    handles = [plt.Line2D([], [], color=colors[c], linewidth=2, label=labels[c]) for c in colors]
    handles += [plt.Line2D([], [], color=INK_2, marker=mk, linestyle=ls, label=m) for m, (mk, ls) in markers.items()]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle("Exp 3: authors' prefix vs prefix written exactly as in the text "
                 "(+ = easier; bars = 95% doc-bootstrap interval)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("figures/aligned_vs_orig_exp3.png", dpi=150)
    print("saved figures/aligned_vs_orig_exp3.png")


if __name__ == "__main__":
    {"forms": build_forms, "analyse": analyse_all}[sys.argv[1]]()
