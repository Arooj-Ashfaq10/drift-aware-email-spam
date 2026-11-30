"""CPU (second-round comment 11): compare the two-stage filter with fine-tuned DistilBERT trained on the same 50 Week-0 labels.

DistilBERT (bert_static_b50) was run for seeds 0-2, so all rows here use seeds 0-2 only. Every model gets a threshold
chosen on the Week-0 evaluation emails (Youden's J); these 100 emails are never part of the labelled Week-0 pool from
which the six demonstrations and the 50 classifier labels are drawn. Results on Weeks 1-11.

usage: python two_stage_vs_bert.py --llm results/trec_main_10seeds/predictions.csv --clf results/trec_classical/predictions.csv
       --bert results/trec_distilbert/predictions.csv --out results/two_stage"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve
from src.metrics import one_minus_roca_pct

ap = argparse.ArgumentParser()
ap.add_argument("--llm", required=True); ap.add_argument("--clf", required=True); ap.add_argument("--bert", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--fracs", type=float, nargs="+", default=[0.2, 0.3])
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
get = lambda f, pol, col: pd.read_csv(f).query("policy == @pol and seed in @a.seeds")[["seed", "period", "id", "y", "score"]].rename(columns={"score": col})
D = get(a.llm, "static", "llm").merge(get(a.clf, "clf_static_b50", "clf"), on=["seed", "period", "id", "y"]).merge(get(a.bert, "bert_static_b50", "bert"), on=["seed", "period", "id", "y"])
print("rows:", len(D), "seeds:", sorted(D.seed.unique()))
youden = lambda y, s: roc_curve(y, s)[2][np.argmax(roc_curve(y, s)[1] - roc_curve(y, s)[0])]


def rates(y, pred):
    return dict(hm=100 * ((pred == 1) & (y == 0)).sum() / (y == 0).sum(), sm=100 * ((pred == 0) & (y == 1)).sum() / (y == 1).sum(), err=100 * (pred != y).mean())


rows = []
for seed, g in D.groupby("seed"):
    w0, ev = g[g.period == 0], g[g.period >= 1]; y = ev.y.values
    th = {m: youden(w0.y, w0[m]) for m in ("llm", "clf", "bert")}
    for m, name in (("llm", "LLM only (static, 6 labels)"), ("clf", "Classifier only (TF-IDF LR, 50)"), ("bert", "DistilBERT (50)")):
        rows.append(dict(seed=seed, method=name, to_llm=100.0 if m == "llm" else 0.0, roca=one_minus_roca_pct(y, ev[m].values), **rates(y, (ev[m] > th[m]).astype(int).values)))
    conf0, conf = (w0.clf - th["clf"]).abs(), (ev.clf - th["clf"]).abs()
    for q in a.fracs:
        route = (conf <= np.quantile(conf0, q)).values
        pred = np.where(route, ev.llm > th["llm"], ev.clf > th["clf"]).astype(int)
        rows.append(dict(seed=seed, method=f"Two-stage ({int(q * 100)}% of Week 0 to LLM)", to_llm=100 * route.mean(), roca=np.nan, **rates(y, pred)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "two_stage_vs_bert_per_seed.csv"), index=False)
S = R.groupby("method", sort=False).agg(to_llm=("to_llm", "mean"), hm=("hm", "mean"), sm=("sm", "mean"), err=("err", "mean"), err_sd=("err", "std"), roca=("roca", "mean")).round(2)
S.to_csv(os.path.join(a.out, "two_stage_vs_bert.csv")); print(S.to_string())
