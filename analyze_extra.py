"""Supervisor review (Dec 2026): ablation/budget family of paired tests and the m = 2 row of the main table,
with the corrected pairing and one bootstrap generator per call (see analyze_revision.py). CPU only.

usage: python analyze_extra.py --out results/trec_analysis"""
import argparse, os
import numpy as np, pandas as pd
from analyze_revision import blocks, holm, paired_roca, two_level_ci
from src.metrics import metrics, one_minus_roca_pct

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/trec_analysis"); ap.add_argument("--n_boot", type=int, default=1000)
a = ap.parse_args()
P = pd.concat([pd.read_csv(f) for f in ("results/trec_main_10seeds/predictions.csv", "results/trec_classical/predictions.csv",
                                         "results/trec_m2/predictions.csv")])
B = blocks(P)
SEC = [("dtr_m6", "recent_even2_m6"), ("dtr_m8", "recent_R1"), ("dtr_m6", "recent_R1"), ("dtr_m8", "randtrig_m8"), ("dtr_m8", "dtr_noreset_m8"),
       ("dtr_m8", "dtr_guard_m8"), ("dtr_m6", "randtrig_m6"), ("inc_sgd_b50", "static")]
rows = [dict(family="secondary", A=x, B=y, **dict(zip(("delta_roca", "lo", "hi", "p"), paired_roca(B, x, y, a.n_boot, 0)))) for x, y in SEC]
E = pd.DataFrame(rows); E["p_holm"] = holm(E.p.to_numpy()); E.round(4).to_csv(os.path.join(a.out, "paired_secondary.csv"), index=False); print(E.round(3).to_string())
# m = 2 (selected on controlled streams): same columns as the main table
g = P[(P.policy == "dtr_m2") & (P.period >= 1)]; per = []
for s, x in g.groupby("seed"):
    m = metrics(x.y, x.pred); per.append(dict(f1=100 * m["f1"], hm=100 * m["fpr"], sm=100 * m["fnr"], roca=one_minus_roca_pct(x.y, x.score)))
per = pd.DataFrame(per); ci = two_level_ci(B, "dtr_m2", a.n_boot, 0)["roca"]
meta = pd.read_csv("results/trec_m2/run_meta.csv"); meta = meta[meta.policy == "dtr_m2"]
r = dict(policy="dtr_m2", seeds=len(per), **{f"{c}_mean": per[c].mean() for c in per}, **{f"{c}_std": per[c].std() for c in per},
         ci_lo=ci[1], ci_hi=ci[2], refreshes=meta.refreshes.mean(), labels_used=meta.labels_used.mean(), labels_inspected=meta.labels_inspected.mean())
pd.DataFrame([r]).round(6).to_csv(os.path.join(a.out, "dtr_m2_row.csv"), index=False); print(pd.DataFrame([r]).round(2).to_string())
