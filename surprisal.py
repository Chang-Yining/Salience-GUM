import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def sentence_surprisal(model, tok, prefix, sentence):
    prefix_ids = tok(prefix + ":").input_ids
    sent_ids = tok(" " + sentence, add_special_tokens=False).input_ids
    full_ids = prefix_ids + sent_ids
    print(tok.convert_ids_to_tokens(full_ids)) 
    full_input = torch.tensor([full_ids]).to(model.device)
    with torch.no_grad():
        logits = model(full_input).logits[0] # (L, V), drop batch dimension
    logprobs = torch.log_softmax(logits[:-1].float(), dim= -1)
    targets = full_input[0, 1:] # drop batch dimension
    token_lp = logprobs.gather(-1, targets[:, None]).squeeze(-1)[len(prefix_ids) -1: ] #(L-1, )
    return token_lp.negative().mean(), len(token_lp)

def batch_surprisal(model, tok, items, batch_size, return_tokens=False):
    """Mean surprisal over sentence tokens for each (prefix, sentence) item -> list of (mean, n_tokens).
    With return_tokens=True each result also has the per-token surprisals of the sentence (float16 array)."""
    prefixes, sents = zip(*items)                      # unzip: strings
    p_ids = tok([p + ":" for p in prefixes]).input_ids
    s_ids = tok([" " + s for s in sents], add_special_tokens=False).input_ids
    encoded = list(zip(p_ids, s_ids))                  # re-zip: one (p, s) token pair per item

    # sort sentences based on prefix + sent length, dim of each element = (orig_idx, (p, s))
    ordered = sorted(enumerate(encoded), key= lambda x: len(x[1][0]) + len(x[1][1])) 

    results = [None] * len(encoded)
    prev_len = 0
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start: start + batch_size]
        seqs = [torch.tensor(p + s) for _, (p, s) in batch]
        prefix_lens = torch.tensor([len(p) for _, (p, _) in batch])
        sents_lens = torch.tensor([len(s) for _, (_, s) in batch])

        # padding
        padded = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        # sorted, so lengths only grow and PyTorch can't reuse its cached (smaller) blocks; on Windows the cache
        # then spills into shared RAM until a CUDA call fails. Free it whenever the length grows.
        if padded.shape[1] > prev_len and torch.cuda.is_available():
            torch.cuda.empty_cache()
            prev_len = padded.shape[1]
        # masking prefix and padding
        pos = torch.arange(padded.shape[1] - 1)
        sent_start = prefix_lens[:,  None] - 1
        sent_end = sent_start + sents_lens[:, None]
        score_mask = (pos[None, :] >= sent_start) & (pos[None, :] < sent_end) 

        full_pos = torch.arange(padded.shape[1])
        attention_mask = full_pos[None, :] < (prefix_lens + sents_lens)[:, None]

        # model inputs (and score_mask, which multiplies token_lp) must live on the model's device
        padded = padded.to(model.device)
        attention_mask = attention_mask.long().to(model.device)
        score_mask = score_mask.to(model.device)

        with torch.inference_mode(True):
            logits = model(input_ids = padded, attention_mask = attention_mask).logits
        logprobs = torch.log_softmax(logits[:, :-1].float(), dim=-1)  # (B, L-1, V)
        targets = padded[:, 1:]                                        # (B, L-1)
        surp = -logprobs.gather(-1, targets[..., None]).squeeze(-1)    # (B, L-1)
        counts = score_mask.sum(1)                                     # (B,)
        means = (surp * score_mask).sum(1) / counts                    # (B,), masked mean per row

        means, counts = means.cpu(), counts.cpu()  # one GPU→CPU copy per batch
        if return_tokens:
            surp_cpu = surp.cpu().numpy()
        for k, (orig_idx, _) in enumerate(batch):
            results[orig_idx] = (means[k].item(), counts[k].item())
            if return_tokens:  # sentence tokens only, in order (row k's sentence starts at sent_start[k])
                a, b = sent_start[k, 0].item(), sent_end[k, 0].item()
                results[orig_idx] += (surp_cpu[k, a:b].astype("float16"),)

    return results

