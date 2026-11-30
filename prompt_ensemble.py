"""CPU (second-round comment 9): does averaging several prompts reduce the variance caused by WHICH demonstrations are chosen?

The 10 seeds of a policy use 10 different demonstration sets on the SAME evaluation emails. An ensemble of E prompts
averages the spam scores (log-odds) of E seeds: for every start seed s, ensemble = seeds s, s+1, ..., s+E-1 (mod 10),
giving 10 ensembles of each size. Labels used = sum over the member runs (each demonstration set is bought separately).
Reported: (1-ROCA)% over Weeks 1-11, mean and std over the 10 ensembles, for E = 1 (single prompt), 3, 5 and 10.

usage: python prompt_ensemble.py --pred results/trec_main_10seeds/predictions.csv --meta results/trec_main_10seeds/run_meta.csv
       --out results/prompt_ensemble"""
import argparse, os
import numpy as np, pandas as pd
from src.metrics import one_minus_roca_pct

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--policies", nargs="+", default=["static", "dtr_m8", "recent_even1_m8", "recent_R1"])
ap.add_argument("--sizes", type=int, nargs="+", default=[1, 3, 5, 10])
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
P = pd.read_csv(a.pred); M = pd.read_csv(a.meta)
P = P[(P.period >= 1) & P.policy.isin(a.policies)]
rows = []
for pol in a.policies:
    W = P[P.policy == pol].pivot_table(index="id", columns="seed", values="score"); y = P[P.policy == pol].groupby("id").y.first().loc[W.index].values
    seeds = sorted(W.columns); n = len(seeds); used = M[M.policy == pol].set_index("seed").labels_used
    for E in a.sizes:
        if E > n: continue
        vals, labs = [], []
        for st in range(n if E < n else 1):
            mem = [seeds[(st + i) % n] for i in range(E)]
            vals.append(one_minus_roca_pct(y, W[mem].mean(axis=1).values)); labs.append(int(used.loc[mem].sum()))
        rows.append(dict(policy=pol, prompts=E, ensembles=len(vals), roca_mean=np.mean(vals), roca_std=np.std(vals, ddof=1) if len(vals) > 1 else 0.0,
                         roca_min=min(vals), roca_max=max(vals), labels_used=int(np.mean(labs))))
R = pd.DataFrame(rows).round(2); R.to_csv(os.path.join(a.out, "prompt_ensemble.csv"), index=False); print(R.to_string(index=False))
