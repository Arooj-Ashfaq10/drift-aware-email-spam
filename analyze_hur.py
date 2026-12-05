"""Analysis of the base-paper (Hur et al., 2026) runs. CPU only, from saved predictions.

TREC 2007: the base paper's JSON prompt (hur_*) on the same 1,100 evaluation emails as the main suite.
  * (1-ROCA)% from the log-odds of the JSON label token (continuous) and from the generated spam_score
  * F1 / hm / sm from the JSON label
  * two-level bootstrap CI and paired bootstrap tests with Holm correction, exactly as in analyze_revision.py
  * the email ids are checked to be identical to the main suite (results/trec_main_10seeds)
SMS: summary of the reproduction (tau = 0.5 and tau chosen by best F1 on the test set, as the paper does).

usage: python analyze_hur.py --out results/hur_analysis
"""
import argparse, os
import numpy as np, pandas as pd
from analyze_revision import blocks, holm, paired_roca, two_level_ci
from src.metrics import metrics, one_minus_roca_pct

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/hur_analysis"); ap.add_argument("--n_boot", type=int, default=1000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0)

# ---------------------------------------------------------------- TREC
H = pd.read_csv("results/hur_trec/trec_predictions.csv"); R = pd.read_csv("results/hur_trec/trec_runs.csv")
M = pd.read_csv("results/trec_main_10seeds/predictions.csv")
ref = M[(M.policy == "static") & (M.seed == 0)][["period", "id", "y"]].sort_values(["period", "id"]).reset_index(drop=True)
for (pol, s), g in H.groupby(["policy", "seed"]):
    g = g[["period", "id", "y"]].sort_values(["period", "id"]).reset_index(drop=True)
    assert g.equals(ref), f"{pol} seed {s}: evaluation emails differ from the main suite"
print("evaluation emails identical to the main suite for every policy and seed")

P = pd.concat([H.assign(score=H.logodds, pred=H.json_label)[["policy", "seed", "period", "id", "y", "score", "pred"]],
               M[M.policy.isin(["static", "zs", "dtr_m8", "dtr_m6"])][["policy", "seed", "period", "id", "y", "score", "pred"]]])
B = blocks(P)
rows = []
for pol in ["hur_zs", "hur_fixed_k5", "hur_fixed_k15", "hur_dtr_m8_k15", "hur_dtr_m6_k15", "hur_weekly_k15", "zs", "static", "dtr_m8", "dtr_m6"]:
    E = P[(P.policy == pol) & (P.period >= 1)]; per = []
    for s, g in E.groupby("seed"):
        m = metrics(g.y, g.pred); per.append(dict(roca=one_minus_roca_pct(g.y, g.score), f1=100 * m["f1"], hm=100 * m["fpr"], sm=100 * m["fnr"]))
    per = pd.DataFrame(per); ci = two_level_ci(B, pol, a.n_boot, rng)["roca"]
    r = dict(policy=pol, seeds=len(per), **{f"{c}_mean": per[c].mean() for c in per}, **{f"{c}_std": per[c].std() for c in per}, ci_lo=ci[1], ci_hi=ci[2])
    if pol.startswith("hur_"):
        q = R[R.policy == pol]; r.update(roca_spamscore_mean=q.roca_json.mean(), roca_spamscore_std=q.roca_json.std(),
                                       labels_used=q.labels_used.mean(), labels_inspected=q.labels_inspected.mean(), parsed=q.parsed.min())
        assert np.isclose(r["roca_mean"], q.roca_logodds.mean()), pol
    rows.append(r)
T = pd.DataFrame(rows); T.round(6).to_csv(os.path.join(a.out, "trec_hur_summary.csv"), index=False); print(T.round(2).to_string())

pairs = [("hur_dtr_m8_k15", "hur_fixed_k15"), ("hur_dtr_m6_k15", "hur_fixed_k15"), ("hur_weekly_k15", "hur_fixed_k15"), ("hur_dtr_m8_k15", "hur_weekly_k15")]
expl = [("hur_fixed_k15", "hur_fixed_k5"), ("hur_fixed_k15", "hur_zs"), ("hur_zs", "zs"), ("hur_zs", "static"), ("hur_fixed_k15", "static"), ("hur_dtr_m8_k15", "dtr_m8")]
out = []
for fam, pp in (("primary", pairs), ("exploratory", expl)):
    res = [(x, y, *paired_roca(B, x, y, a.n_boot, rng)) for x, y in pp]
    adj = holm(np.array([r[5] for r in res]))
    out += [dict(family=fam, a=x, b=y, delta=d, lo=lo, hi=hi, p=p, p_holm=h) for (x, y, d, lo, hi, p), h in zip(res, adj)]
D = pd.DataFrame(out); D.round(6).to_csv(os.path.join(a.out, "trec_hur_paired.csv"), index=False); print(D.round(3).to_string())
W = R.pivot(index="seed", columns="policy", values="roca_logodds")
print("seeds where hur_dtr_m8 < hur_weekly:", int((W.hur_dtr_m8_k15 < W.hur_weekly_k15).sum()), "| < hur_fixed_k15:", int((W.hur_dtr_m8_k15 < W.hur_fixed_k15).sum()))

# ---------------------------------------------------------------- SMS
S = pd.read_csv("results/hur_sms/sms_llm_runs.csv"); rows = []
for th in ("0.5", "test"):
    for (st, te, k), g in S[S.threshold == th].groupby(["setting", "test", "k"]):
        rows.append(dict(threshold=th, setting=st, test=te, k=k, seeds=len(g), acc=g.acc.mean(), acc_std=g.acc.std(), acc_min=g.acc.min(), acc_max=g.acc.max(),
                         f1=g.f1.mean(), fpr=g.fpr.mean(), fnr=g.fnr.mean()))
pd.DataFrame(rows).round(6).to_csv(os.path.join(a.out, "sms_llm_table.csv"), index=False); print(pd.DataFrame(rows).round(3).to_string())
