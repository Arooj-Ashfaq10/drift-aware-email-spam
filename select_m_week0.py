"""CPU (second-round comment 5): choose the monitor multiplier m from Week 0 only, without looking at later weeks.

Week 0 is treated as a stable period. It is split in time into `--parts` consecutive windows of equal duration; for every
ordered pair of windows (i < j) the label-free monitor statistic d(i, j) / noise(i) is computed exactly as in the main
monitor (char 3-5-gram hashing centroids, cosine distance, noise floor = mean split-half distance of the reference
window). Because all windows come from the same stable week, every value is a ratio the monitor sees without real drift.
m is set to the smallest value above a chosen quantile of these ratios (default: the maximum, i.e. no alarm at all inside
Week 0). The script then reports the refresh schedule this m gives on the 12-week stream.

usage: python select_m_week0.py --parsed trec07p_parsed.csv.gz --out results/select_m_week0"""
import argparse, json, os
import numpy as np, pandas as pd
from src.email_data import build_email_stream
from src.strategies import period_stats, dtr_schedule

ap = argparse.ArgumentParser()
ap.add_argument("--parsed", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--parts", type=int, nargs="+", default=[2, 3, 4]); ap.add_argument("--quantile", type=float, default=1.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
s = build_email_stream(a.parsed, 12, 50)
w0 = s[s.period == 0].copy()
rows, ratios_all = [], {}
for K in a.parts:
    t0, t1 = w0.recv.min(), w0.recv.max()
    frac = (w0.recv - t0) / (t1 - t0 + pd.Timedelta(seconds=1))
    sub = w0.assign(period=np.minimum((frac * K).astype(int), K - 1))
    c, nz = period_stats(sub)
    r = [(1 - float(c[i] @ c[j])) / nz[i] for i in range(K) for j in range(i + 1, K)]
    ratios_all[K] = r
    rows.append(dict(parts=K, emails_per_window=int(len(w0) / K), ratio_min=round(min(r), 2), ratio_max=round(max(r), 2),
                     ratio_mean=round(float(np.mean(r)), 2)))
R = pd.DataFrame(rows); print(R.to_string(index=False))
allr = np.concatenate(list(ratios_all.values())); m_sel = float(np.ceil(np.quantile(allr, a.quantile)))
print(f"selected m (quantile {a.quantile} of all Week-0 ratios, rounded up) = {m_sel:g}")
c12, nz12 = period_stats(s)
sched = {}
for m in sorted(set([2, 3, 4, 6, 8, 16, m_sel])):
    sch, _ = dtr_schedule(c12, nz12, m); sched[str(m)] = sch
    print(f"m={m:g}: refreshes before periods {sch} (n={len(sch)})")
R.to_csv(os.path.join(a.out, "week0_ratios.csv"), index=False)
json.dump(dict(selected_m=m_sel, quantile=a.quantile, ratios={str(k): v for k, v in ratios_all.items()}, schedules=sched),
          open(os.path.join(a.out, "select_m_week0.json"), "w"), indent=2)
