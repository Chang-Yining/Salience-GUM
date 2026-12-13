import pickle
from pathlib import Path
import pandas as pd

def load_split(split):
    with open(f'data/exp3/head_n_prompt11_{split}.pkl', 'rb') as f:
        exp3 = pickle.load(f)
    with open(f'data/exp2/sal_prompt11_{split}.pkl', 'rb') as f:
        sal = pickle.load(f)
    with open(f'data/exp2/nonsal_prompt11_{split}.pkl', 'rb') as f:
        nonsal = pickle.load(f)
    return exp3, sal, nonsal

def find_period(seq):
    """Smallest p such that seq is seq[:p] repeated."""
    n = len(seq)
    for p in range(1, n + 1):
        if n % p == 0 and seq == seq[:p] * (n // p):
            return p


def parse_exp3_doc(raw_doc):
    heads, sents = zip(*(prompt.split(": ", maxsplit=1) for prompt, _ in raw_doc))
    saliences = [s for _, s in raw_doc]
    n_sents = find_period(list(sents))

    # One entity per chunk of n_sents rows; its first row has the head and salience.
    entity_heads, entity_sals = heads[::n_sents], saliences[::n_sents]
    assert list(heads) == [h for h in entity_heads for _ in range(n_sents)]
    assert saliences == [s for s in entity_sals for _ in range(n_sents)]
    return list(sents[:n_sents]), list(zip(entity_heads, entity_sals))

def parse_exp2_doc(raw_doc, sents):
    n_sents = len(sents)
    assert len(raw_doc) % n_sents == 0
    entities = [[raw_doc[i][0].removesuffix(": " + sents[0]), raw_doc[i][1]] for i in range(0, len(raw_doc), n_sents)]

    # Row i is entity i // n_sents paired with sentence k = i % n_sents.
    # Rebuilding each prompt from its parts checks the suffix was removed, the sentence order,
    # and that prefix and salience are constant within each chunk.
    for i, (prompt, salience) in enumerate(raw_doc):
        prefix, entity_sal = entities[i // n_sents]
        assert prompt == f"{prefix}: {sents[i % n_sents]}", (i, prompt)
        assert salience == entity_sal, (i, prompt)

    return entities

sent_rows = []
entity_rows = []

SPLITS = ["train", "test", "dev"]
for split in SPLITS:
    exp3, sal, nonsal = load_split(split)  # three pickle.load calls
    for doc_idx, (doc3, sal_doc, nonsal_doc) in enumerate(zip(exp3, sal, nonsal, strict=True)):
        doc_id = f"{split}_{doc_idx:03d}"
        sents, exp3_entities = parse_exp3_doc(doc3)
        assert all(s > 0 for _, s in sal_doc) and all(s == 0 for _, s in nonsal_doc)
        exp2_entities = parse_exp2_doc(sal_doc + nonsal_doc, sents)  # ← your exercise
        sent_dics = [{"doc_id": doc_id, "split": split, "sent_idx": id, "sentence": sent} for id, sent in enumerate(sents)]
        entity_dics = [{"exp": "exp2", "doc_id": doc_id, "entity_idx": id, "prefix": entity, "salience": salience } for id, (entity, salience) in enumerate(exp2_entities) ] + [{"exp": "exp3", "doc_id": doc_id, "entity_idx": id, "prefix": entity, "salience": salience } for id, (entity, salience) in enumerate(exp3_entities) ]
        sent_rows.extend(sent_dics)
        entity_rows.extend(entity_dics)


out_dir = Path("data/processed")
out_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(sent_rows).to_parquet(out_dir / "sentences.parquet", index=False)
pd.DataFrame(entity_rows).to_parquet(out_dir / "entities.parquet", index=False)