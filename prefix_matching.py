"""Prefix-matching score (PS) per attention head: an induction-head detector (Olsson et al. 2022;
Aoyama & Wilcox 2025, Eq. 2).

Feed a random token sequence x repeated twice. For each token in the second copy, PS is the attention
it pays to the token *after* its earlier occurrence. Random tokens rule out memorized patterns.
Writes results/ps/{model_name}_{revision}.json.
"""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def prefix_matching_scores(model, vocab_size, n_seqs=20, length=50, seed=0):
    """Returns a (n_layers, n_heads) tensor of PS, averaged over n_seqs random sequences."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab_size, (n_seqs, length), generator=gen)
    inputs = torch.cat([x, x], dim=1).to(model.device)                # (n_seqs, 2L)
    with torch.inference_mode():
        attentions = model(inputs, output_attentions=True).attentions  # per layer: (n_seqs, heads, 2L, 2L)
    query = torch.arange(length, 2 * length)  # every position in the second copy
    key = query - length + 1                  # the token right after its earlier occurrence
    return torch.stack([att[:, :, query, key].mean(dim=(0, 2)) for att in attentions]).float().cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--revisions", nargs="+", default=["main"])
    args = parser.parse_args()

    model_name = args.model.split("/")[-1]
    out_dir = Path("results/ps")
    out_dir.mkdir(parents=True, exist_ok=True)
    for revision in args.revisions:
        tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=revision, dtype="float32", attn_implementation="eager",  # eager returns attention weights
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )
        ps = prefix_matching_scores(model, vocab_size=len(tok))
        layer, head = divmod(ps.argmax().item(), ps.shape[1])
        result = {"revision": revision, "best_ps": ps.max().item(), "best_layer": layer, "best_head": head, "ps": ps.tolist()}
        (out_dir / f"{model_name}_{revision}.json").write_text(json.dumps(result))
        print(f"{model_name}@{revision}: best PS {result['best_ps']:.3f} (layer {layer}, head {head})")
