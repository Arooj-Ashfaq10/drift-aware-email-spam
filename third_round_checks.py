"""CPU (third-round comments 1, 4, 7). Light: only saved predictions are read.

(1) Label-free two-stage filter: thresholds fixed at the models' natural decision point (LLM log-odds 0, classifier
    decision function 0) and the confidence band set as a quantile of |classifier score| on the UNLABELED Week-0
    evaluation emails, so no labels beyond the 6 demonstrations and 50 classifier labels are used (at most 56).
(4) Paired bootstrap that also resamples emails within each week (seeds, then weeks as blocks, then emails within the
    chosen weeks), for the primary comparisons and static vs zero-shot.
(7) Size of the second-token term of the complete-word verbalizer: log p("am" | ..."Sp") = full - first for "Spam".

usage: python third_round_checks.py --main results/trec_main_10seeds/predictions.csv --clf results/trec_classical/predictions.csv
       --verb results/verbalizer_check/verbalizer_scores.csv --out results/third_round"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import rankdata

ap = argparse.ArgumentParser()
ap.add_argument("--main", required=True); ap.add_argument("--clf", required=True); ap.add_argument("--verb", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=1000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)


def roca(y, s):
    y = np.asarray(y); r = rankdata(np.asarray(s, float)); n1 = (y == 1).sum(); n0 = len(y) - n1
    return 100 * (1 - (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rates(y, p):
    return dict(hm=100 * ((p == 1) & (y == 0)).sum() / (y == 0).sum(), sm=100 * ((p == 0) & (y == 1)).sum() / (y == 1).sum(), err=100 * (p != y).mean())


P = pd.read_csv(a.main); C = pd.read_csv(a.clf)
# ---------------- (1) label-free two-stage ----------------
L = P[P.policy == "static"][["seed", "period", "id", "y", "score"]].rename(columns={"score": "llm"})
K = C[C.policy == "clf_static_b50"][["seed", "period", "id", "score"]].rename(columns={"score": "clf"})
D = L.merge(K, on=["seed", "period", "id"]); rows = []
for seed, g in D.groupby("seed"):
    w0, ev = g[g.period == 0], g[g.period >= 1]; y = ev.y.values
    rows.append(dict(seed=seed, routing="LLM only (threshold 0)", to_llm=100.0, **rates(y, (ev.llm > 0).astype(int).values)))
    rows.append(dict(seed=seed, routing="Classifier only (threshold 0)", to_llm=0.0, **rates(y, (ev.clf > 0).astype(int).values)))
    conf0, conf = w0.clf.abs(), ev.clf.abs()                     # no labels: distance to the default threshold 0
    for q in (0.1, 0.2, 0.3, 0.5):
        route = (conf <= np.quantile(conf0, q)).values
        pred = np.where(route, ev.llm > 0, ev.clf > 0).astype(int)
        rows.append(dict(seed=seed, routing=f"Two-stage, {int(q * 100)}% of Week 0 to LLM", to_llm=100 * route.mean(), **rates(y, pred)))
R = pd.DataFrame(rows)
S = R.groupby("routing", sort=False).agg(to_llm=("to_llm", "mean"), hm=("hm", "mean"), hm_sd=("hm", "std"), sm=("sm", "mean"), sm_sd=("sm", "std"),
                                         err=("err", "mean"), err_sd=("err", "std")).round(1)
S.to_csv(os.path.join(a.out, "two_stage_labelfree.csv")); print(S.to_string(), "\n")

# ---------------- (4) bootstrap with emails resampled within weeks ----------------
Q = P[P.period >= 1]
arr = {(pol, s, t): (g.y.values, g.score.values) for (pol, s, t), g in Q.groupby(["policy", "seed", "period"])}
weeks = list(range(1, 12)); rng = np.random.default_rng(0)


def stat(a_, b_, seeds_a, seeds_b, ww, idx):
    da = []
    for sa, sb in zip(seeds_a, seeds_b):
        v = []
        for pol, s in ((a_, sa), (b_, sb)):
            y = np.concatenate([arr[(pol, s, t)][0][idx[t]] for t in ww]); x = np.concatenate([arr[(pol, s, t)][1][idx[t]] for t in ww]); v.append(roca(y, x))
        da.append(v[0] - v[1])
    return np.mean(da)


out = []
for x, y_ in [("dtr_m8", "static"), ("dtr_m8", "recent_even1_m8"), ("dtr_m8", "active_even1_m8"), ("static", "zs")]:
    sx = sorted({s for (p, s, t) in arr if p == x}); sy = sorted({s for (p, s, t) in arr if p == y_})
    full = {t: np.arange(len(arr[(x, sx[0], t)][0])) for t in weeks}
    pair_y = sy if len(sy) == len(sx) else [sy[0]] * len(sx)
    obs = stat(x, y_, sx, pair_y, weeks, full); d = []
    for _ in range(a.B):
        pick = rng.integers(0, len(sx), len(sx)); ss = [sx[i] for i in pick]; sb = [pair_y[i] for i in pick]
        ww = list(rng.choice(weeks, len(weeks))); idx = {t: rng.integers(0, len(full[t]), len(full[t])) for t in set(ww)}
        d.append(stat(x, y_, ss, sb, ww, idx))
    d = np.array(d); p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    out.append(dict(comparison=f"{x} vs {y_}", delta=obs, lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=p))
O = pd.DataFrame(out).round(3); O.to_csv(os.path.join(a.out, "paired_with_email_resampling.csv"), index=False); print(O.to_string(index=False), "\n")

# ---------------- (7) second-token term of the complete-word verbalizer ----------------
V = pd.read_csv(a.verb); V["diff"] = V.full - V["first"]
print(V.groupby("model")["diff"].describe().round(6))
V.groupby("model")["diff"].describe().to_csv(os.path.join(a.out, "verbalizer_second_token.csv"))
