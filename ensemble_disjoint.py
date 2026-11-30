"""CPU (third-round comment 5): disjoint prompt ensembles and a simple test of "3-prompt static" vs dtr_m6 at 18 labels.

Static and dtr_m6 are available for seeds 0-19 (seeds 10-19 from the extra Kaggle stage). Static seeds are split into six
disjoint triples (0-2, 3-5, ..., 15-17); each triple's ensemble is the mean spam score of its three prompts (18 labels).
The comparison with single-prompt dtr_m6 (18 labels, seeds 0-19) uses a bootstrap that resamples triples, dtr_m6 seeds
and weeks (the same weeks for both arms, so the arms stay paired on emails).

usage: python ensemble_disjoint.py --pred results/trec_main_10seeds/predictions.csv results/trec_extra/predictions.csv
       --out results/prompt_ensemble"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import rankdata

ap = argparse.ArgumentParser()
ap.add_argument("--pred", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=2000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
P = pd.concat([pd.read_csv(f) for f in a.pred]); P = P[(P.period >= 1) & P.policy.isin(["static", "dtr_m6"])]


def roca(y, s):
    r = rankdata(s); n1 = (y == 1).sum(); n0 = len(y) - n1
    return 100 * (1 - (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


W = {pol: g.pivot_table(index=["period", "id"], columns="seed", values="score") for pol, g in P.groupby("policy")}
Y = P.groupby(["period", "id"]).y.first().loc[W["static"].index]
periods = W["static"].index.get_level_values(0).values; weeks = np.arange(1, 12)
st_seeds = sorted(W["static"].columns); dt_seeds = sorted(W["dtr_m6"].columns)
triples = [st_seeds[i:i + 3] for i in range(0, len(st_seeds) - 2, 3)]
S = {tuple(t): W["static"][t].mean(axis=1).values for t in triples}; D = {s: W["dtr_m6"][s].values for s in dt_seeds}
y = Y.values


def mean_roca(cols, ww):
    m = np.isin(periods, ww) if ww is not None else np.ones(len(y), bool)
    idx = np.concatenate([np.where(periods == w)[0] for w in ww]) if ww is not None else np.arange(len(y))
    return np.mean([roca(y[idx], c[idx]) for c in cols])


ens = [S[tuple(t)] for t in triples]; single_st = [W["static"][s].values for s in st_seeds]; dts = [D[s] for s in dt_seeds]
res = dict(static_single=mean_roca(single_st, None), static_single_sd=np.std([roca(y, c) for c in single_st], ddof=1),
           static_3prompt_disjoint=mean_roca(ens, None), static_3prompt_sd=np.std([roca(y, c) for c in ens], ddof=1),
           dtr_m6_single=mean_roca(dts, None), dtr_m6_sd=np.std([roca(y, c) for c in dts], ddof=1),
           n_triples=len(triples), n_static=len(st_seeds), n_dtr=len(dt_seeds))
rng = np.random.default_rng(0); d = []
for _ in range(a.B):
    ww = list(rng.choice(weeks, len(weeks)))
    e = [ens[i] for i in rng.integers(0, len(ens), len(ens))]; t = [dts[i] for i in rng.integers(0, len(dts), len(dts))]
    d.append(mean_roca(e, ww) - mean_roca(t, ww))
d = np.array(d); obs = res["static_3prompt_disjoint"] - res["dtr_m6_single"]
res.update(delta=obs, lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
R = pd.Series(res).round(3); R.to_csv(os.path.join(a.out, "ensemble_disjoint.csv")); print(R.to_string())
