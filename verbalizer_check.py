"""GPU (second-round comment 8): is the Phi-3.5-mini result (six demonstrations worse than zero-shot) a verbalizer artefact?

In both tokenizers "Spam" is split into two tokens ("Sp" + "am") while "Ham" is one token, and the main runs score only
the FIRST answer token. This script re-scores zero-shot and the static prompt (Week-0 demonstrations, same selection rule
and seeds as run_email_drift.py) on the same evaluation emails with three verbalizers:
  first   : log p(first token of "Spam") - log p(first token of "Ham")      (main runs)
  full    : log p("Spam" token sequence) - log p("Ham" token sequence)       (complete words, teacher forcing)
  lower   : full-sequence score for the lower-case words "spam" / "ham"
and reports (1-ROCA)% over Weeks 1-11 for each model, policy and verbalizer.

usage: python verbalizer_check.py --parsed trec07p_parsed.csv.gz --out results/verbalizer_check
       --models microsoft/Phi-3.5-mini-instruct Qwen/Qwen2.5-3B-Instruct --seeds 0 1 2"""
import argparse, os, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.email_data import build_email_stream
from src.strategies import window, select
from src.common import build_system_prompt
from src.metrics import one_minus_roca_pct


def chat(tok, system_prompt, text):
    msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        return tok.apply_chat_template([{"role": "user", "content": system_prompt + "\n\nEmail: " + text}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def seq_logprob(model, tok, prompts, label, bs=8):
    """Sum of log-probabilities of the label's token sequence after each prompt, plus the first-token log-probability."""
    full_lp, first_lp = [], []
    for i in range(0, len(prompts), bs):
        P = prompts[i:i + bs]
        p_ids = [tok(p, add_special_tokens=False).input_ids for p in P]
        f_ids = [tok(p + label, add_special_tokens=False).input_ids for p in P]
        L = max(len(f) for f in f_ids); pad = tok.pad_token_id
        inp = torch.full((len(P), L), pad); att = torch.zeros((len(P), L), dtype=torch.long)
        for j, f in enumerate(f_ids):                                   # left padding
            inp[j, L - len(f):] = torch.tensor(f); att[j, L - len(f):] = 1
        K = max(len(f) - len(p) for p, f in zip(p_ids, f_ids)) + 1      # label tokens sit at the end (left padding)
        try:
            lg = model(input_ids=inp.to(model.device), attention_mask=att.to(model.device), logits_to_keep=K).logits
        except TypeError:
            lg = model(input_ids=inp.to(model.device), attention_mask=att.to(model.device)).logits
        logp = torch.log_softmax(lg[:, -K:, :].float(), -1).cpu()             # positions L-K .. L-1 only
        for j, (p, f) in enumerate(zip(p_ids, f_ids)):
            assert f[:len(p)] == p, "label does not extend the prompt tokenization"
            tgt = f[len(p):]
            lps = [logp[j, K - len(tgt) - 1 + q, t].item() for q, t in enumerate(tgt)]
            full_lp.append(sum(lps)); first_lp.append(lps[0])
    return np.array(full_lp), np.array(first_lp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsed", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["microsoft/Phi-3.5-mini-instruct", "Qwen/Qwen2.5-3B-Instruct"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only for smoke tests: evaluate this many emails")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    s = build_email_stream(a.parsed, 12, 50); ev = s[s.evalset].reset_index(drop=True)
    if a.limit: ev = ev.groupby("period").head(max(2, a.limit // 12)).reset_index(drop=True)
    w0 = window(s, 0); rows, preds = [], []
    for name in a.models:
        tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="auto").eval()
        prompts_by_policy = {("zs", 0): build_system_prompt([], 0)}
        for seed in a.seeds:
            ex, _, _ = select(w0, a.k, seed * 1000, "random")
            prompts_by_policy[("static", seed)] = build_system_prompt(ex, 0)
        for (pol, seed), sp in prompts_by_policy.items():
            t0 = time.time(); P = [chat(tok, sp, t) for t in ev.msg_text]
            sc = {}
            fs, f1s = seq_logprob(model, tok, P, "Spam"); fh, f1h = seq_logprob(model, tok, P, "Ham")
            ls, _ = seq_logprob(model, tok, P, "spam"); lh, _ = seq_logprob(model, tok, P, "ham")
            sc = dict(first=f1s - f1h, full=fs - fh, lower=ls - lh)
            m = ev.period >= 1
            for v, x in sc.items():
                rows.append(dict(model=name, policy=pol, seed=seed, verbalizer=v, roca=one_minus_roca_pct(ev.label[m].values, x[m.values]),
                                 acc_at_0=100 * float(((x[m.values] > 0).astype(int) == ev.label[m].values).mean())))
            preds.append(pd.DataFrame(dict(model=name, policy=pol, seed=seed, id=ev.id, period=ev.period, y=ev.label, **sc)))
            print(f"done {name} {pol} seed={seed} | {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "verbalizer_check.csv"), index=False)
            pd.concat(preds).to_csv(os.path.join(a.out, "verbalizer_scores.csv"), index=False)
        del model; torch.cuda.empty_cache()
    R = pd.DataFrame(rows); print(R.groupby(["model", "policy", "verbalizer"]).roca.mean().round(2).unstack().to_string())


if __name__ == "__main__":
    main()
