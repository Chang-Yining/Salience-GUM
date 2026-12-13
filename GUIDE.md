# Replicating Lin & Zeldes (2026), Exp 2 and Exp 3: a step-by-step guide

You write the code. Each step says what to build, which ideas you need, and a
**checkpoint**, meaning a number or assertion you can test against, so you know the step works
before you move on. Do the steps in order. When you finish one, bring your code back for review.

---

## 0. What Exp 3 actually computes

For every document *d*, every entity *e* in *d*, and every sentence *s* in *d*:

1. Build the prompt `"<head noun of e>: <s>"`.
2. Run it through a causal LM and get token surprisals `-log p(w_i | w_<i)`.
3. Keep **only the sentence tokens**: drop the head noun, the colon, and the space after it. Average them to get `Surp(e, s)`.

Then aggregate:

4. Entity score: `Surp(e) = mean over s of Surp(e, s)`, which is the overline term in Eq. 1.
5. Within each document, z-score the entity scores: `z(e) = (Surp(e) - μ_d) / σ_d`.
6. Group entities by salience score (0–5), average the z-scores, and report the decrease `mean_z(0) - mean_z(k)`
   (positive = entity k makes the doc less surprising than a score-0 entity, as in the paper's figures).

Targets to replicate (Exp 3, decrease relative to score 0):

| score | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| DistilGPT-2 (Fig. 4) | 0.19 | 0.17 | 0.37 | 0.48 | 0.51 |
| GPT-2 small (Fig. 10) | 0.20 | 0.23 | 0.44 | 0.56 | 0.66 |

Exp 2 is the same computation, but the prompt is the entity's full first non-pronominal
mention instead of the head noun. Its targets (Fig. 2 and Fig. 9): DistilGPT-2 gives 0.12/0.08/0.21/0.25/0.37,
and GPT-2 gives 0.12/0.12/0.19/0.30/0.39.

> Side note: z-scoring is why the log base (nats or bits) doesn't matter. Make sure you can explain why.

---

## The data, as it actually is

Your description was close, but the real layout is flatter:

```
data/exp3/head_n_prompt11_{train,dev,test}.pkl   # 191 / 32 / 32 docs
  list[doc]
    doc = list[(prompt: str, salience: int)]      # one row per (entity, sentence) pair
    prompt = "Research: Research on adult - learned second language ( L2 ) has ..."
```

- Rows are **entity-major**. A document with N sentences and E entities has E×N rows.
  The first N rows are entity 1 with sentences 1..N, the next N rows are entity 2, and so on.
  - dev doc 0: 2088 rows = 87 entities × 24 sentences.
- **Don't group rows by head string.** Different entities can share a head noun. For example, dev doc 3
  has two separate "Life" entities, so the "Life" rows form one run of 76 = 2×38 rows.
  Group by chunks of N instead.
- 5,504 dev prompts contain more than one colon. In Exp 3, split on the **first** `": "` only.
  In Exp 2, don't split at all (see Step 1c).
- The sentences are GUM-tokenized text (`"( L2 )"`, `"adult - learned"`). Leave them as they are.
  Both conditions see the same text, so this doesn't bias the comparison.
- Exp 2 stores salient (1–5) and non-salient (0) entities in **separate files**:
  `sal_prompt11_*.pkl` and `nonsal_prompt11_*.pkl`. Doc *i* in one file is doc *i* in the other.
  Merge them per document **before** z-scoring, because μ_d and σ_d use all entities in the doc.
- Row counts for Exp 3: dev 121k, test 129k, train 867k, so about 1.1M forward passes in total.
- The pickles contain no doc IDs or genres. The genre analysis in Section 5 needs a doc→genre map.
  Dev and test have 32 docs each, which is 2 per genre, probably in GUM's alphabetical file order.
  Confirm that ordering with the authors before you trust it.

---

## Step 0: Environment

`arena-env` doesn't have torch. Make a fresh environment for this project (your GPU is an RTX 4060 Laptop with 8 GB):

```bash
conda create -n salience python=3.11 -y
```
```bash
conda activate salience
```
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```
```bash
pip install transformers accelerate pandas pyarrow scipy matplotlib tqdm
```

Optional: set `HF_HOME` to a drive with plenty of space. Model checkpoints add up fast in Step 8.

**Checkpoint:** `torch.cuda.is_available()` returns `True`, and
`torch.cuda.get_device_name(0)` shows the 4060.

---

## Step 1: Organize the data once (`prepare_data.py`)

**Goal:** turn the 9 pickles into two tidy tables, save them, and never touch the pickles again.
Every later step reads only these tables, for both experiments.

```
data/processed/sentences.parquet   # one row per sentence
    doc_id, split, sent_idx, sentence

data/processed/entities.parquet    # one row per entity, both experiments
    exp, doc_id, entity_idx, prefix, salience
    # exp = "exp2" | "exp3";  prefix = head noun (exp3) or full mention (exp2)
```

**Why two tables instead of one row per prompt:** the prompts are a cross product, entities × sentences
within each doc. Storing them flat repeats every sentence E times, which is what the pickles do.
In Step 3 you rebuild the prompts with one `merge` on `doc_id`, using `prefix + ": " + sentence`.

### 1a. Give every document a unique ID
Use `doc_id = f"{split}_{i:03d}"`, not the bare index `i`. Every split has a doc 0, so in Step 5, when
you pool all splits and z-score `groupby("doc_id")`, a bare index would silently merge three different
documents into one z-score group. Nothing would crash. The numbers would just be wrong.

### 1b. Exp 3: find the sentences and the entities
For each doc in `exp3/head_n_prompt11_{split}.pkl`:
1. Split every prompt on the **first** `": "` to get `(head, sentence)`.
2. Find N, the *period* of the sentence sequence: the smallest divisor N of `len(rows)` for which
   `sents == sents[:N] * (len(rows) // N)`. **Trap:** `len(set(sents))` doesn't work, because
   50 docs repeat a sentence (5 dev, 5 test, 40 train).
3. `sents[:N]` gives the doc's sentence rows. Each chunk of N rows gives one entity row
   (head and salience from the chunk's first row).
4. Asserts, so a bad file fails loudly instead of giving silent garbage. Inside every chunk:
   - the head never changes
   - the salience never changes

### 1c. Exp 2: merge the two files, reusing Exp 3's sentences
Doc *i* in `exp2/sal_*`, `exp2/nonsal_*` and `exp3/head_n_*` is the same document, with the same
sentences in the same order. I checked all 255 docs.
1. **Don't split Exp 2 prompts on `": "`.** 39 full-mention prefixes contain `": "` themselves
   (1 dev, 11 test, 27 train), so splitting would cut the prefix in half. You already know the
   sentences from 1b, so get the prefix by removing the known `": " + sentence` from the **end**
   of each prompt.
2. Chunk each file by the same N from 1b. Asserts:
   - `len(rows) % N == 0`
   - every prompt in a chunk ends with `": " + sents[k]`, in order
   - the prefix and the salience are constant within the chunk
   - salience is 1–5 in the `sal` file and exactly 0 in the `nonsal` file
3. Concatenate the salient entities, then the non-salient ones, with `entity_idx` running continuously
   across both. This merge is what lets Step 5 z-score over *all* of a document's entities.

### 1d. Save, then reload and re-check
Write both parquet files. Then load them back and recompute the counts below from the parquet files,
not from your in-memory objects. That confirms the files on disk are correct.

### Checkpoints
- Dev doc 0 has 24 sentences, 87 Exp 3 entities (the first is `Research`, salience 1), and 130 Exp 2 entities.
- Entity counts by salience score:

| exp | split | entities | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|
| exp3 | dev | 2,396 | 2047 | 166 | 78 | 34 | 37 | 34 |
| exp3 | test | 2,644 | 2265 | 179 | 79 | 45 | 29 | 47 |
| exp3 | train | 15,383 | 13790 | 707 | 285 | 192 | 129 | 280 |
| exp2 | dev | 4,217 | 3783 | 108 | 82 | 62 | 60 | 122 |
| exp2 | test | 4,551 | 4113 | 101 | 85 | 73 | 50 | 129 |
| exp2 | train | 27,924 | 25846 | 734 | 281 | 241 | 193 | 629 |

**Notice that the two experiments have different entity sets.** Exp 2 has about 1.8× more entities,
and almost 4× more score-5 entities in dev (122 vs 34). So `entity_idx` in Exp 2 and Exp 3 refer to
different things, and you can't join them on it. Why Exp 3 has fewer entities isn't stated in the paper.
One possibility is that entities without a usable head noun were dropped. Ask the authors before you
compare the two experiments' effect sizes directly.

Only about 34 dev entities have score 5 in Exp 3, so dev alone gives noisy numbers. Use dev to debug,
and all splits for the replication.

---

## Step 2: Surprisal for one prompt, by hand (`surprisal.py`)

Load `distilgpt2` with `AutoModelForCausalLM` and `AutoTokenizer`. Write
`sentence_surprisal(model, tok, head, sentence) -> (mean_surprisal, n_tokens)`.

Ideas you need:
- **Off-by-one:** `logits[:, t]` is the distribution over token `t+1`.
  The surprisal of token `t` comes from `logits[:, t-1]`.
- `torch.log_softmax` followed by `.gather(...)` on the actual next-token ids.
- **Clean prefix boundary:** tokenize the two parts separately and concatenate the ids:
  - `prefix_ids = tok(head + ":").input_ids`
  - `sent_ids = tok(" " + sentence, add_special_tokens=False).input_ids`

  This way you know exactly which positions are sentence tokens. If you tokenized the whole string and
  tried to find the boundary afterwards, BPE could merge across it.
- Print `tok.convert_ids_to_tokens(...)` for one example and actually look at it. Different model
  families add BOS or EOS tokens differently. GPT-2 and Pythia add nothing, and OLMo might.
  The `add_special_tokens` setting above deals with that, but check it anyway.

**Checkpoint:** `Research: Introduction` gives a finite number with `n_tokens == 1`. The same sentence
should usually get lower surprisal after a topical head than after an off-topic one. Try `Language:`
vs `Banana:` on a sentence about L2 learning.

---

## Step 3: Batch it

Running 1.1M prompts one at a time is too slow. Write
`batch_surprisal(model, tok, items, batch_size) -> list[(mean, n)]`, where `items` is a list of
`(prefix, sentence)` pairs. Tokenize the two parts separately (as in Step 2): `len(prefix_ids)` tells you
where the score mask starts.

Ideas you need:
- GPT-2 and Pythia tokenizers have no pad token. You still have to pad, and a pad id is safe because masked positions are never scored.
- Pass `attention_mask`. Use right padding: with absolute or rotary positions, right padding keeps every real token at the same position it had unbatched.
- Build a per-token **score mask**: 1 only on sentence tokens, 0 on prefix and padding.
  Then the mean is `(surp * mask).sum(1) / mask.sum(1)`.
- **Sort by length** before you batch. This cuts padding waste a lot.
- Use `torch.inference_mode()`, and move the results to CPU once per batch, not once per item.

**Checkpoint:** on 200 random dev items, the batched results match Step 2's unbatched results
to within 1e-6 in fp64 (fp32 has about 1e-3 of shape-dependent noise, which can hide small bugs). This test is the most important one in the whole project: it catches padding
and off-by-one bugs, which otherwise just show up as plausible-looking wrong numbers.

---

## Step 4: Run a split and cache the raw results (`run_surprisal.py`)

Keep **computation** separate from **analysis**. The forward passes are expensive and the analysis is
cheap, so save one row per (doc, entity, sentence):

```
doc_id, entity_idx, sent_idx, salience, prefix, mean_surprisal, n_tokens
```

Write it to `results/{exp}/{model_name}__{revision}__{split}.parquet`, and use a CLI like
`--exp --model --revision --split --dtype --batch-size`. Steps 7–8 are just this script run in a loop.

**Checkpoint:** time distilgpt2 on dev and note the rows/s figure. Use it to estimate how long
train will take before you launch it.

---

## Step 5: Analysis (`analyze.py`)

From the parquet files:
1. Group by (doc, entity) and take the mean over sentences. This gives `Surp(e)`.
2. Z-score within each doc. Decide `ddof`: pandas `.std()` defaults to ddof=1, numpy to ddof=0. Write your choice down.
3. Group by salience, take the mean of z, and report the decrease from the score-0 mean: `mean_z(0) - mean_z(k)`.
4. Plot a horizontal bar chart like Fig. 4.

Decisions to note, since the paper doesn't fully specify them:
- Which splits did they use? Probably all 255 docs. Report dev+test and all splits separately.
- The paper averages sentence-level means (each sentence counts equally). The alternative is pooling
  tokens (long sentences count more). Use the paper's method, then try the other one as a robustness check.

**Checkpoint:** distilgpt2 should land near the Fig. 4 numbers, with a near-monotone increase from
score 1 to score 5 and scores 1 and 2 swapped. If the direction comes out flipped, check the sign of
the difference. If the magnitudes are off by a factor of about 2, check the Step 3 test again.

**Don't move on to scaling until this matches.**

---

## Step 6: Exp 2

The merge already happened in Step 1c, so Exp 2 just means rerunning Steps 4–5 on the
`exp == "exp2"` rows. If Step 1 was done properly, this step is just changing one argument, `--exp exp2`.
**Checkpoint:** Fig. 2 numbers, and the effect is smaller than in Exp 3.

Exp 2 prompts are longer (a full phrase vs one word), so batches carry more padding and run slower.
There are also about 1.8× as many entities. Measure rows/s again before you launch train.

---

## Step 7: Scaling (Pythia and OLMo on 8 GB)

This is inference only and the sequences are short (≤ about 150 tokens), so weight memory dominates.
Windows takes roughly 0.5–1 GB of VRAM, which leaves about 7 GB.

| model | params | fp32 | bf16 | on 8 GB? |
|---|---|---|---|---|
| pythia-70m / 160m / 410m | 0.07–0.4B | ≤1.6 GB | — | yes, use fp32 like the paper |
| pythia-1b | 1.0B | 4 GB | 2 GB | yes |
| pythia-1.4b | 1.4B | 5.6 GB | 2.8 GB | yes (bf16 is the comfortable option) |
| pythia-2.8b | 2.8B | 11 GB | 5.6 GB | bf16 only, small batch (largest that fits) |
| pythia-6.9b / 12b | 7–12B | — | 14+ GB | **no** |
| OLMo-2 1B (`allenai/OLMo-2-0425-1B`) | 1.5B | 6 GB | 3 GB | yes in bf16 |
| OLMo-2 7B | 7B | — | 14 GB | **no** |

- 4-bit quantization would let a 7B model fit, but then you're also changing the model, which confounds a clean scaling curve. Use cloud or HPC compute for 6.9B+ instead.
- **dtype check:** run pythia-410m in both fp32 and bf16 on dev and compare the final Δz per score.
  If they agree to about 0.01, mixing dtypes across model sizes is safe. Report the comparison.
- Pythia is the right scaling suite here: every size was trained on the same data in the same order,
  so model size is the only thing that changes.

---

## Step 8: Training dynamics

- Pythia publishes 154 checkpoints per size: `step0`, then `step1, 2, 4 … 512` (log-spaced), then
  every 1000 steps up to `step143000`. Load one with `from_pretrained(name, revision="step3000")`.
- OLMo also has intermediate-checkpoint branches. List them with
  `huggingface_hub.list_repo_refs(repo)` rather than guessing names.
- Budget: each checkpoint is a full download. Use pythia-160m or 410m, about 15–20 log-spaced
  checkpoints, and dev+test only (250k rows). Delete each checkpoint from the HF cache once it's processed.
- Questions worth asking: when does the Δz(5) − Δz(0) gap first appear? Does it show up before or after
  the model's overall loss settles? Does the score 1 vs 2 swap persist across training?

---

## Optional: genre analysis (Section 5)
This needs the doc→genre mapping (see the data notes above). Then run per-genre t-tests on
z(salient) vs z(non-salient), corrected for multiple comparisons.
