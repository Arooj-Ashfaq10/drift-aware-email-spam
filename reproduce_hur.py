"""Reproduction of the base paper: Hur, Seo, Hwang, Min, "Are large language models effective for detecting spam messages?",
International Journal of Information Security 25:127 (2026), doi 10.1007/s10207-026-01283-5, and its transfer to TREC 2007 email.

Stages (--stage):
  sms_ml   CPU. Naive Bayes, KNN (k=1) and XGBoost with TF-IDF / hashing / count features on the English SMS data,
           in-domain (their Table 3) and old -> new drift (their Table 16).
  sms_llm  GPU. Qwen2.5-3B-Instruct with their naive prompt: 0/5/10/15-shot on D_new (their Table 14) and 15 FIXED examples from
           D_old tested on D_old and D_new (their Table 16).
  trec     GPU. The same prompt and protocol on our 1,100 TREC 2007 evaluation emails ("SMS" -> "email" in the prompt):
           fixed examples from Week 0, and the same prompt with its examples refreshed (DTDR schedule, weekly).

Taken from the paper: prompts (Appendix A), spam:ham = 3:2 examples, 6:2:2 split, 5,000+5,000 messages sampled from the Super SMS
dataset, greedy decoding with at most 128 new tokens and otherwise default generation settings, JSON output with label and spam_score,
prediction = spam_score >= tau, tau = 0.5 or chosen by maximum F1.
NOT given in the paper, our choices: the examples and their order (drawn at random, one draw per seed), the example scores (0.9 for spam
as in their prompt, 0.1 for ham), random seeds, the 10,000 sampled messages. D_old is used without exact duplicates: the error rates in
their Table 16 are multiples of 1/903 (ham) and 1/131 (spam), which is 20% of the 5,171 distinct messages.
The set on which their threshold is chosen is not stated, so three versions are reported: tau = 0.5; tau chosen on the validation
split of the data the examples come from (usable in practice); tau chosen on the test set itself (optimistic upper bound).

usage: python reproduce_hur.py --stage sms_ml sms_llm --out OUT --seeds 0 1 2 3 4
       python reproduce_hur.py --stage trec --parsed trec07p_parsed.csv.gz --out OUT --seeds 0 1 2 3 4 5 6 7 8 9"""
import argparse, copy, json, os, re, time, zipfile
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from src.metrics import metrics, one_minus_roca_pct

UCI = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SUPER = "https://raw.githubusercontent.com/smspamresearch/spstudy/HEAD/Data/super_sms_dataset.csv"
SYSTEM = "You are a careful {kind} spam classifier. Return ONLY valid JSON, no extra text."
USER = ("Classify the following {kind} as spam (1) or ham (0).\nRules:\n- Output MUST be JSON with keys: label, spam_score\n"
        "- label: 1 for spam, 0 for ham\n- spam_score: a number between 0 and 1 representing the probability of spam\n")


def build_user(kind, examples, text):
    tag = "SMS" if kind == "SMS" else "Email"; s = USER.format(kind=kind)
    if examples:
        s += "Examples:\n" + "".join(f'{tag}: """{t}"""\nOutput: {{"label": {y}, "spam_score": {0.9 if y else 0.1}}}\n' for t, y in examples)
    return s + f'{tag}: """{text}"""'


def parse_json(s):
    """(label, spam_score), NaN where missing."""
    m = re.search(r'"?label"?\s*:\s*"?([01])\b', s); q = re.search(r'"?spam_score"?\s*:\s*"?([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)', s)
    lab = float(m.group(1)) if m else np.nan; sc = float(q.group(1)) if q else np.nan
    return lab, (sc if 0 <= sc <= 1 else np.nan)


# ---------------------------------------------------------------- data
def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def split622(df, seed):
    """Stratified 6:2:2 split."""
    rng = np.random.default_rng(seed); part = np.empty(len(df), dtype=object)
    for y in (0, 1):
        ix = rng.permutation(np.where(df.label.values == y)[0]); n = len(ix); a, b = int(round(.6 * n)), int(round(.8 * n))
        part[ix[:a]] = "train"; part[ix[a:b]] = "val"; part[ix[b:]] = "test"
    return df.assign(part=part)


def load_sms(cache, seed=0):
    import requests
    os.makedirs(cache, exist_ok=True)
    def get(url, name):
        p = os.path.join(cache, name)
        if not os.path.exists(p):
            r = requests.get(url, timeout=180); r.raise_for_status(); open(p, "wb").write(r.content)
        return p
    z = zipfile.ZipFile(get(UCI, "uci.zip"))
    rows = [l.split("\t", 1) for l in z.read("SMSSpamCollection").decode("utf8").split("\n") if "\t" in l]
    old = pd.DataFrame(dict(text=[t for _, t in rows], label=[int(l == "spam") for l, _ in rows]))
    n_raw = len(old); old = old.drop_duplicates("text").reset_index(drop=True); old["text"] = old.text.str.strip()
    sup = pd.read_csv(get(SUPER, "super.csv"), encoding="cp1252", encoding_errors="replace").dropna()
    sup = pd.DataFrame(dict(text=sup.SMSes.astype(str).str.strip(), label=sup.Labels.astype(int)))
    sup = sup[sup.text.str.len() > 0].reset_index(drop=True); rng = np.random.default_rng(seed)
    new = sup.iloc[np.concatenate([rng.choice(np.where(sup.label == y)[0], 5000, replace=False) for y in (1, 0)])].reset_index(drop=True)
    oldkeys = set(map(norm, old.text)); new["in_old"] = [norm(t) in oldkeys for t in new.text]; old["in_old"] = True
    info = dict(old_raw=n_raw, old_distinct=len(old), super_total=len(sup), super_spam=int(sup.label.sum()), new_total=len(new),
                new_also_in_old=int(new.in_old.sum()), new_spam_also_in_old=int(new[new.label == 1].in_old.sum()))
    return split622(old, seed), split622(new, seed), info


# ---------------------------------------------------------------- evaluation
def best_tau(y, s):
    c = np.unique(s); f = [metrics(y, (s >= t).astype(int))["f1"] for t in c]
    return float(c[int(np.argmax(f))])


def evaluate(y, s, tau, **info):
    y = np.asarray(y); s = np.asarray(s); m = metrics(y, (s >= tau).astype(int))
    return dict(**info, tau=tau, n=len(y), **{k: m[k] for k in ("acc", "precision", "recall", "f1", "fpr", "fnr")}, auc=roc_auc_score(y, s))


def three_taus(y, s, yv, sv, **info):
    return [evaluate(y, s, .5, threshold="0.5", **info), evaluate(y, s, best_tau(yv, sv), threshold="val", **info),
            evaluate(y, s, best_tau(y, s), threshold="test", **info)]


# ---------------------------------------------------------------- stage sms_ml
def sms_ml(a, old, new):
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neighbors import KNeighborsClassifier
    from xgboost import XGBClassifier
    nltk.download("stopwords", quiet=True); sw = set(stopwords.words("english")); st = PorterStemmer()
    prep = lambda T: [" ".join(st.stem(w) for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in sw) for t in T]
    for d in (old, new):
        d["prep"] = prep(d.text)
    P = lambda d, p: d[d.part == p]
    rows = []
    for setting, tr, tests in [("in-domain", new, {"new": new}), ("drift", old, {"old": old, "new": new})]:
        for vn, mk in [("tfidf", TfidfVectorizer), ("hash", lambda: HashingVectorizer(alternate_sign=False)), ("count", CountVectorizer)]:
            v = mk(); X = v.fit_transform(P(tr, "train").prep); y = P(tr, "train").label.values
            Xv = v.transform(P(tr, "val").prep); yv = P(tr, "val").label.values
            best = max(((XGBClassifier(learning_rate=lr, n_estimators=n, n_jobs=4, random_state=0).fit(X, y)) for lr in (.1, .01) for n in (100, 200, 300)),
                       key=lambda c: metrics(yv, c.predict(Xv))["f1"])
            for mn, c in [("NB", MultinomialNB().fit(X, y)), ("KNN", KNeighborsClassifier(1).fit(X, y)), ("XGBoost", best)]:
                for tn, te in tests.items():
                    te = P(te, "test"); s = c.predict_proba(v.transform(te.prep))[:, 1]
                    rows.append(evaluate(te.label.values, s, .5, setting=setting, method=mn, features=vn, test=tn))
                    if tn == "new" and setting == "drift":
                        k = ~te.in_old.values; rows.append(evaluate(te.label.values[k], s[k], .5, setting=setting, method=mn, features=vn, test="new_no_overlap"))
    R = pd.DataFrame(rows); R.round(4).to_csv(os.path.join(a.out, "sms_ml.csv"), index=False); print(R.round(4).to_string(index=False), flush=True)


# ---------------------------------------------------------------- LLM
class JsonLLM:
    """Greedy JSON generation. Returns label, spam_score and the log-odds of the label token (1 vs 0) at the position where it is written."""
    def __init__(self, model, batch, share_prefix=False):      # share_prefix changes only the speed (checked in tests/check_hur_prefix.py)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch; self.batch = batch; self.share_prefix = share_prefix; self.tok = AutoTokenizer.from_pretrained(model); self.tok.padding_side = "left"
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        gpu = torch.cuda.is_available()
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16 if gpu else torch.float32, device_map={"": 0} if gpu else None).eval()
        self.one, self.zero = (self.tok.encode(c, add_special_tokens=False)[0] for c in "10")

    def run(self, kind, examples, texts):
        from transformers import StoppingCriteria, StoppingCriteriaList
        torch, tok = self.torch, self.tok
        class Closed(StoppingCriteria):                      # a sequence is finished once its JSON object is closed
            def __init__(s, n): s.n = n
            def __call__(s, ids, scores, **k):
                return torch.tensor(["}" in t for t in tok.batch_decode(ids[:, s.n:])], device=ids.device)
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM.format(kind=kind)}, {"role": "user", "content": build_user(kind, examples, t)}],
                                           tokenize=False, add_generation_prompt=True) for t in texts]
        out = [None] * len(texts); order = np.argsort([len(p) for p in prompts])
        enc_all = [tok(p, add_special_tokens=False).input_ids for p in prompts]; pre, cache = 0, None
        if self.share_prefix and len(texts) > 1:             # the instruction and the examples are the same for all messages: read them once
            a, b = min(enc_all), max(enc_all)                # common prefix of all token lists = common prefix of the smallest and the largest
            while pre < min(map(len, enc_all)) - 1 and a[pre] == b[pre]: pre += 1
            with torch.no_grad(): cache = self.model(input_ids=torch.tensor([a[:pre]], device=self.model.device), use_cache=True, logits_to_keep=1).past_key_values
        for i in range(0, len(order), self.batch):
            ix = order[i:i + self.batch]; suf = [enc_all[j][pre:] for j in ix]; w = max(map(len, suf)); head = enc_all[ix[0]][:pre]
            enc = dict(input_ids=torch.tensor([head + [tok.pad_token_id] * (w - len(q)) + q for q in suf], device=self.model.device),
                       attention_mask=torch.tensor([[1] * pre + [0] * (w - len(q)) + [1] * len(q) for q in suf], device=self.model.device))
            if cache is not None:
                c = copy.deepcopy(cache); c.batch_repeat_interleave(len(ix)); enc["past_key_values"] = c
            n = pre + w
            with torch.no_grad():
                g = self.model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=128, pad_token_id=tok.pad_token_id,
                                        stopping_criteria=StoppingCriteriaList([Closed(n)]), return_dict_in_generate=True, output_logits=True)
            gen = g.sequences[:, n:]
            for r, j in enumerate(ix):
                txt = tok.decode(gen[r], skip_special_tokens=True); lab, sc = parse_json(txt); lo = np.nan
                for step, tid in enumerate(gen[r].tolist()):
                    if tid in (self.one, self.zero):
                        l = g.logits[step][r].float(); lo = float(l[self.one] - l[self.zero]); break
                out[j] = (lab, sc, lo)
        D = pd.DataFrame(out, columns=["json_label", "spam_score", "logodds"]); D["parsed"] = D.json_label.notna() & D.spam_score.notna()
        D["spam_score"] = D.spam_score.fillna(D.json_label).fillna(0.0)          # unreadable answer: the message is delivered (ham)
        D["json_label"] = D.json_label.fillna((D.spam_score >= .5).astype(float)).astype(int); D["logodds"] = D.logodds.fillna(0.0)
        return D


def n_spam(k):
    return int(round(.6 * k))


def draw_examples(pool, k, seed):
    rng = np.random.default_rng(seed); ix = []
    for y, n in ((1, n_spam(k)), (0, k - n_spam(k))):
        ix += list(rng.choice(np.where(pool.label.values == y)[0], n, replace=False))
    return [(pool.text.values[i], int(pool.label.values[i])) for i in rng.permutation(ix)]


def sms_llm(a, old, new):
    llm = JsonLLM(a.model, a.batch); P = lambda d, p: d[d.part == p].reset_index(drop=True); pred_path = os.path.join(a.out, "sms_predictions.csv"); rows = []
    if a.limit:                                             # smoke test only
        old, new = (d[(d.part == "train") | (d.groupby(["part", "label"]).cumcount() < a.limit)].reset_index(drop=True) for d in (old, new))
    def val(d):                                             # up to 500 validation messages, class ratio kept
        v = P(d, "val"); return v.iloc[np.random.default_rng(1).permutation(len(v))[:500]].reset_index(drop=True)
    def run(setting, k, seed, exs, tests, vd):
        t0 = time.time(); dv = llm.run("SMS", exs, vd.text.tolist())
        for tn, te in tests.items():
            D = llm.run("SMS", exs, te.text.tolist()); y = te.label.values
            D.assign(setting=setting, k=k, seed=seed, test=tn, row=np.arange(len(te)), y=y, in_old=te.in_old.values).to_csv(
                pred_path, mode="a", header=not os.path.exists(pred_path), index=False)
            info = dict(setting=setting, k=k, seed=seed, test=tn, parsed=D.parsed.mean())
            rows.extend(three_taus(y, D.spam_score.values, vd.label.values, dv.spam_score.values, **info))
            m = metrics(y, D.json_label.values); rows.append(dict(info, threshold="json_label", tau=np.nan, n=len(y), **{q: m[q] for q in ("acc", "precision", "recall", "f1", "fpr", "fnr")},
                                                                  auc=roc_auc_score(y, D.logodds.values)))
            if tn == "new" and setting == "drift":
                q = ~te.in_old.values; rows.extend(three_taus(y[q], D.spam_score.values[q], vd.label.values, dv.spam_score.values, **dict(info, test="new_no_overlap")))
        pd.DataFrame(rows).round(4).to_csv(os.path.join(a.out, "sms_llm_runs.csv"), index=False)
        print(f"done {setting} k={k} seed={seed} {time.time() - t0:.0f}s", flush=True)
    run("in-domain", 0, 0, [], {"new": P(new, "test")}, val(new))
    for s in a.seeds:
        for k in (5, 10, 15):
            run("in-domain", k, s, draw_examples(P(new, "train"), k, 100 * s + k), {"new": P(new, "test")}, val(new))
        run("drift", 15, s, draw_examples(P(old, "train"), 15, 100 * s + 15), {"old": P(old, "test"), "new": P(new, "test")}, val(old))
    R = pd.DataFrame(rows); G = R.groupby(["setting", "test", "k", "threshold"])[["acc", "precision", "recall", "f1", "fpr", "fnr", "auc", "parsed"]].agg(["mean", "std"]).round(4)
    G.columns = ["_".join(c) for c in G.columns]; G.to_csv(os.path.join(a.out, "sms_llm_summary.csv")); print(G[["acc_mean", "acc_std", "f1_mean", "auc_mean", "parsed_mean"]].to_string(), flush=True)


# ---------------------------------------------------------------- stage trec
def select_email(pool, k, seed, dup_thr=.9):
    """Same labelling procedure as src.strategies.select (random inspection order, near-duplicates skipped), with their 3:2 spam:ham ratio."""
    from src.strategies import vec
    rng = np.random.default_rng(seed); need = {1: n_spam(k), 0: k - n_spam(k)}; ch, cv, ins = [], [], 0
    for i in rng.permutation(len(pool)):
        if not any(need.values()): break
        r = pool.iloc[int(i)]; ins += 1; y = int(r.label)
        if need[y] <= 0: continue
        v = vec([r.ex_text])
        if any(float((v @ c.T).toarray()[0, 0]) > dup_thr for c in cv): continue
        ch.append((r.ex_text, y)); cv.append(v); need[y] -= 1
    return [ch[j] for j in rng.permutation(len(ch))], ins, len(ch)


def trec(a):
    from src.email_data import build_email_stream
    from src.strategies import dtr_schedule, period_stats, periodic_schedule, window
    S = build_email_stream(a.parsed, 12, 50); T = 12; cents, noise = period_stats(S); m8, _ = dtr_schedule(cents, noise, 8); m6, _ = dtr_schedule(cents, noise, 6)
    specs = {"hur_zs": (0, []), "hur_fixed_k5": (5, []), "hur_fixed_k15": (15, []), "hur_dtr_m8_k15": (15, m8), "hur_dtr_m6_k15": (15, m6), "hur_weekly_k15": (15, periodic_schedule(T, 1))}
    json.dump({n: s for n, (_, s) in specs.items()}, open(os.path.join(a.out, "trec_schedules.json"), "w"))
    pp, mp = os.path.join(a.out, "trec_predictions.csv"), os.path.join(a.out, "trec_runs.csv"); llm = JsonLLM(a.model, a.batch, share_prefix=True); ev = {t: S[(S.period == t) & S.evalset] for t in range(T)}
    if a.limit: ev = {t: e.groupby("label").head(a.limit) for t, e in ev.items()}
    for s in a.seeds:
        memo = {}                                           # (k, week the examples come from, scored week) -> predictions, shared by the policies of one seed
        for name, (k, sched) in specs.items():
            if a.only and name not in a.only or (k == 0 and s != 0): continue
            t0 = time.time(); src, ins, used, ref, rows = 0, 0, 0, 0, []; exs = []
            if k: exs, ins, used = select_email(window(S, 0), k, s * 1000)
            for t in range(T):
                if t >= 2 and t in sched:
                    exs, i2, u2 = select_email(window(S, t - 1), k, s * 1000 + t); src = t; ins += i2; used += u2; ref += 1
                if (k, src, t) not in memo: memo[k, src, t] = llm.run("email", exs, ev[t].msg_text.tolist())
                rows.append(memo[k, src, t].assign(policy=name, seed=s, period=t, id=ev[t].id.values, y=ev[t].label.values))
            D = pd.concat(rows); D.to_csv(pp, mode="a", header=not os.path.exists(pp), index=False); E = D[D.period >= 1]
            R = dict(policy=name, seed=s, k=k, refreshes=ref, labels_used=used, labels_inspected=ins, parsed=E.parsed.mean(), roca_json=one_minus_roca_pct(E.y, E.spam_score),
                     roca_logodds=one_minus_roca_pct(E.y, E.logodds), **{f"{q}_score05": v for q, v in metrics(E.y, (E.spam_score >= .5).astype(int)).items() if q in ("f1", "fpr", "fnr", "acc")},
                     **{f"{q}_label": v for q, v in metrics(E.y, E.json_label).items() if q in ("f1", "fpr", "fnr", "acc")}, seconds=round(time.time() - t0))
            pd.DataFrame([R]).to_csv(mp, mode="a", header=not os.path.exists(mp), index=False); print(R, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", required=True, choices=["sms_ml", "sms_llm", "trec"]); ap.add_argument("--out", required=True); ap.add_argument("--parsed")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct"); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--only", nargs="+"); ap.add_argument("--limit", type=int, default=0, help="smoke test: messages per class"); ap.add_argument("--cache", default="sms_data")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); json.dump(vars(a), open(os.path.join(a.out, "config_" + "_".join(a.stage) + ".json"), "w"), indent=1)
    if {"sms_ml", "sms_llm"} & set(a.stage):
        old, new, info = load_sms(a.cache); print(info, flush=True); json.dump(info, open(os.path.join(a.out, "sms_data_info.json"), "w"), indent=1)
        if "sms_ml" in a.stage: sms_ml(a, old.copy(), new.copy())
        if "sms_llm" in a.stage: sms_llm(a, old, new)
    if "trec" in a.stage: trec(a)
