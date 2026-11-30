"""CPU: summarise the controlled-stream LLM runs (second-round comment 4) and the TREC m=2 runs (comment 5).

(1-ROCA)% over periods 1-11 (all) and over the periods after the first change (post), mean and std over seeds; paired
bootstrap of the difference DTDR - control (seeds resampled, then periods resampled as blocks; 1,000 replicates).

usage: python controlled_analysis.py --ctrl a/predictions.csv b/predictions.csv --ctrl_meta a/run_meta.csv b/run_meta.csv
       --trec results/trec_m2/predictions.csv --trec_meta results/trec_m2/run_meta.csv
       --main results/trec_main_10seeds/predictions.csv --out results/controlled_llm"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from src.metrics import one_minus_roca_pct  # reference implementation; auc_pct below is checked against it

FIRST = {"sudden": 3, "recurring": 4}


def auc_pct(y, s):
    """(1-ROCA)% via the Mann-Whitney statistic with ties counted as one half."""
    y = np.asarray(y); ranks = rankdata(np.asarray(s, float))
    n1 = (y == 1).sum(); n0 = len(y) - n1
    return 100 * (1 - (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roca(df):
    return auc_pct(df.y.values, df.score.values)


def paired_boot(P, a, b, periods, B=1000, seed=0):
    """Seeds resampled, then periods resampled as blocks; per seed the pooled (1-ROCA)% difference, averaged."""
    rng = np.random.default_rng(seed); seeds = sorted(set(P.seed))
    arr = {}
    for pol in (a, b):
        for (s, t), g in P[(P.policy == pol) & P.period.isin(periods)].groupby(["seed", "period"]):
            arr[(pol, s, t)] = (g.y.values, g.score.values)
    def diff(ss, tt):
        out = []
        for s in ss:
            v = []
            for pol in (a, b):
                y = np.concatenate([arr[(pol, s, t)][0] for t in tt]); x = np.concatenate([arr[(pol, s, t)][1] for t in tt]); v.append(auc_pct(y, x))
            out.append(v[0] - v[1])
        return np.mean(out)
    obs = diff(seeds, periods); d = np.array([diff(rng.choice(seeds, len(seeds)), rng.choice(periods, len(periods))) for _ in range(B)])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), min(p, 1.0)


ap = argparse.ArgumentParser()
ap.add_argument("--ctrl", nargs="+", required=True); ap.add_argument("--ctrl_meta", nargs="+", required=True)
ap.add_argument("--trec", required=True); ap.add_argument("--trec_meta", required=True); ap.add_argument("--main", required=True)
ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
P = pd.concat([pd.read_csv(f) for f in a.ctrl]); M = pd.concat([pd.read_csv(f) for f in a.ctrl_meta])
rows, tests = [], []
for scn, g in P.groupby("scenario"):
    post = list(range(FIRST[scn], 12)); allp = list(range(1, 12))
    for pol, h in g.groupby("policy"):
        r_all = [roca(x[x.period >= 1]) for _, x in h.groupby("seed")]; r_post = [roca(x[x.period.isin(post)]) for _, x in h.groupby("seed")]
        mm = M[(M.scenario == scn) & (M.policy == pol)]
        rows.append(dict(scenario=scn, policy=pol, seeds=len(r_all), roca_all=np.mean(r_all), sd_all=np.std(r_all, ddof=1) if len(r_all) > 1 else 0,
                         roca_post=np.mean(r_post), sd_post=np.std(r_post, ddof=1) if len(r_post) > 1 else 0,
                         labels=mm.labels_used.mean(), refreshes=mm.refreshes.mean()))
    gg = g[g.policy != "zs"]
    for x, y in [("dtr_m8", "even_m8"), ("dtr_m8", "randtrig_m8"), ("dtr_m8", "static"), ("dtr_m2", "even_m2"), ("dtr_m2", "randtrig_m2"),
                 ("dtr_m2", "static"), ("dtr_m8", "oracle"), ("dtr_m8", "recent_R1")]:
        for name, per in (("all", allp), ("post", post)):
            o, lo, hi, p = paired_boot(gg, x, y, per); tests.append(dict(scenario=scn, comparison=f"{x} vs {y}", periods=name, delta=o, lo=lo, hi=hi, p=p))
R = pd.DataFrame(rows).round(2); T = pd.DataFrame(tests).round(3)
x0 = P[P.period >= 1].head(1100); assert abs(auc_pct(x0.y, x0.score) - one_minus_roca_pct(x0.y.values, x0.score.values)) < 1e-6
R.to_csv(os.path.join(a.out, "controlled_summary.csv"), index=False); T.to_csv(os.path.join(a.out, "controlled_paired.csv"), index=False)
print(R.to_string(index=False)); print(T.to_string(index=False))

# TREC m = 2 (10 seeds) next to the main policies
Q = pd.concat([pd.read_csv(a.trec), pd.read_csv(a.main)]); Q = Q[Q.period >= 1]
Mt = pd.read_csv(a.trec_meta)
keep = ["static", "dtr_m8", "dtr_m6", "recent_R1", "dtr_m2", "recent_even9_m2", "randtrig_m2"]
rows = []
for pol in keep:
    h = Q[Q.policy == pol]; r = [roca(x) for _, x in h.groupby("seed")]
    rows.append(dict(policy=pol, seeds=len(r), roca=np.mean(r), sd=np.std(r, ddof=1)))
S = pd.DataFrame(rows).round(2); S.to_csv(os.path.join(a.out, "trec_m2_summary.csv"), index=False); print(S.to_string(index=False))
print(Mt.groupby("policy")[["refreshes", "labels_used", "labels_inspected"]].mean())
tt = []
QQ = Q.copy()
for x, y in [("dtr_m2", "recent_even9_m2"), ("dtr_m2", "randtrig_m2"), ("dtr_m2", "static"), ("dtr_m2", "recent_R1")]:
    o, lo, hi, p = paired_boot(QQ, x, y, list(range(1, 12))); tt.append(dict(comparison=f"{x} vs {y}", delta=o, lo=lo, hi=hi, p=p))
T2 = pd.DataFrame(tt).round(3); T2.to_csv(os.path.join(a.out, "trec_m2_paired.csv"), index=False); print(T2.to_string(index=False))
