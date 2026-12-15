from surprisal import batch_surprisal, sentence_surprisal
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import pandas as pd
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument("--dtype", type=str, default="float32")
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    # how the prefix is written (sentence is never changed). orig = the authors' capitalized prefix;
    # space = " " + orig; case = the word's most common in-text form; aligned = " " + in-text form;
    # topic = "Topic: " + in-text form; eos = "<|endoftext|> " + in-text form (neutral Attention Sink at pos 0).
    parser.add_argument("--prefix_mode", choices=["orig", "space", "case", "aligned", "topic", "eos"], default="orig")
    parser.add_argument("--save_tokens", action="store_true", help="also save per-token sentence surprisals")
    parser.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")


    args = parser.parse_args()

    # get tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        dtype = args.dtype,
        device_map = "cuda" if torch.cuda.is_available() else "cpu"
    )

    #fetch data
    entity_df = pd.read_parquet("data/processed/entities.parquet", filters=[("exp", "==", args.exp)])
    sentence_df = pd.read_parquet("data/processed/sentences.parquet", filters=[("split", "==", args.split)])

    merged = pd.merge(entity_df, sentence_df, on="doc_id", how="inner")
    if args.limit:
        merged = merged.head(args.limit)

    if args.prefix_mode in ("case", "aligned", "topic", "eos"):
        forms_path = Path(f"data/processed/{args.exp}_forms.parquet")
        assert forms_path.exists(), f"missing {forms_path} (build in-text forms first)"
        forms = pd.read_parquet(forms_path, columns=["doc_id", "entity_idx", "form"])
        merged = merged.merge(forms, on=["doc_id", "entity_idx"], how="left", validate="many_to_one")
        assert merged["form"].notna().all()
    word = merged["form"] if args.prefix_mode in ("case", "aligned", "topic", "eos") else merged["prefix"]
    lead = {
        "orig": "",
        "case": "",
        "space": " ",
        "aligned": " ",
        "topic": "Topic: ",
        "eos": "<|endoftext|> ",
    }[args.prefix_mode]
    merged["prompt_prefix"] = lead + word

    items = list(zip(merged["prompt_prefix"], merged["sentence"]))

    test_surprisal, test_n = sentence_surprisal(model, tokenizer, items[0][0], items[0][1])
    print(f"{test_surprisal}, {test_n}")

    result = batch_surprisal(model, tokenizer, items, args.batch_size, return_tokens=args.save_tokens)
    # fp32 batched vs unbatched differ by ~1e-3 (padding changes shapes), so compare with a tolerance
    print(abs(test_surprisal.item() - result[0][0]) < 1e-2)
    print(test_n == result[0][1])
    merged["mean_surprisal"] = [r[0] for r in result]
    merged["n_tokens"] = [r[1] for r in result]

    # orig keeps the old folder so earlier results stay where they were; other modes get their own
    exp_dir = args.exp if args.prefix_mode == "orig" else f"{args.exp}_{args.prefix_mode}"
    out_dir = Path(f"results/{exp_dir}/{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = args.model.split("/")[-1]  # "EleutherAI/pythia-70m" -> "pythia-70m"
    tag = f"{model_name}_{args.revision}" + ("_sample" if args.limit else "")
    if args.save_tokens:  # per-token file: same rows and order, one float16 list per row
        tokens = merged[["doc_id", "entity_idx", "sent_idx"]].copy()
        tokens["token_surprisal"] = [r[2] for r in result]
        tokens.to_parquet(out_dir / f"{tag}_tokens.parquet", index=False)
    if args.prefix_mode == "orig" and args.save_tokens and (out_dir / f"{tag}.parquet").exists():
        print("orig results already exist; wrote only the per-token file")  # never overwrite old results
    else:
        merged.drop(columns="prompt_prefix").to_parquet(out_dir / f"{tag}.parquet", index=False)
