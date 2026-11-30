"""GPU (second-round comment 4): run the FULL DTDR pipeline (frozen LLM + demonstration refresh) on controlled drift
streams where the drift time is known, and compare drift-triggered timing with equal-budget scheduled refresh.

Streams are built as in synthetic_drift.py: 12 periods, each email drawn from source B (TREC Weeks 6-11) with probability
pi_t, otherwise from source A (TREC Week 0). Emails are sampled WITHOUT replacement over the whole stream, so a
demonstration can never be an evaluation email. Scenarios (full strength, mag = 1):
  sudden:    pi = 1 from period 3 on                      (change at 3; not at 6, because one evenly spaced refresh
             lands at period 7, which would make the equal-budget control coincide with the oracle refresh)
  recurring: pi = 1 in periods 4, 5, 8, 9, else 0         (changes at 4, 6, 8, 10)
Period 0 is split 60/40 into a labelled pool and evaluation emails, as in the real stream. Each period has
`--n_per_period` emails (monitor + labelled pool) and a class-balanced evaluation sample of 50 spam + 50 ham.

Policies (all use the run_email_drift.py selection rule and cost accounting):
  zs, static, dtr_m{m} (label-free monitor, m from --mults), even_m{m} (same number of refreshes, evenly spaced),
  randtrig_m{m} (same number at random times), oracle (one refresh right after each true change), recent_R1 (weekly).
The stream itself varies with the seed.

usage: python controlled_llm.py --parsed trec07p_parsed.csv.gz --out results/controlled_llm --scenarios sudden recurring
       --seeds 0 1 2 3 4 --no_4bit"""
import argparse, json, os, time
import numpy as np, pandas as pd
from src.email_data import build_email_stream
from src.llm import CachedClassifier, make_backend
from src.strategies import period_stats, dtr_schedule, even_schedule, random_schedule, periodic_schedule
from run_email_drift import run_policy

T = 12
PI = {"sudden": lambda t: 1.0 if t >= 3 else 0.0, "recurring": lambda t: 1.0 if t in (4, 5, 8, 9) else 0.0}
CHANGES = {"sudden": [3], "recurring": [4, 6, 8, 10]}


def make_stream(s, scn, n, n_eval, seed):
    """Controlled stream with the columns run_policy needs. A = Week 0, B = Weeks 6-11, no email used twice."""
    rng = np.random.default_rng(10_000 + seed)
    A = s[s.period == 0].sample(frac=1, random_state=rng.integers(1 << 31)).reset_index(drop=True)
    B = s[s.period >= 6].sample(frac=1, random_state=rng.integers(1 << 31)).reset_index(drop=True)
    ia = ib = 0; parts = []
    for t in range(T):
        nb = int(round(n * PI[scn](t))); na = n - nb
        g = pd.concat([A.iloc[ia:ia + na], B.iloc[ib:ib + nb]]); ia += na; ib += nb
        if ia > len(A) or ib > len(B):
            raise ValueError("not enough source emails; lower --n_per_period")
        g = g.assign(period=t, split="eval", evalset=False)
        if t == 0:                                            # 60 % labelled pool, 40 % evaluation candidates
            for y in (0, 1):
                ix = g.index[g.label == y].to_numpy(); ix = rng.permutation(ix)
                g.loc[ix[: int(0.6 * len(ix))], "split"] = "pool"
        for y in (0, 1):
            ix = g.index[(g.label == y) & ((t > 0) | (g.split == "eval"))].to_numpy()
            g.loc[rng.choice(ix, n_eval, replace=False), "evalset"] = True
        parts.append(g)
    st = pd.concat(parts, ignore_index=True)
    st["id"] = np.arange(len(st))                              # fresh ids; original TREC id kept for traceability
    st["recv"] = pd.Timestamp("2007-01-01", tz="UTC") + pd.to_timedelta(st.period * 7 * 24 * 3600 + st.groupby("period").cumcount(), unit="s")
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsed", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["hf", "mock"], default="hf"); ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--no_4bit", action="store_true"); ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--scenarios", nargs="+", default=["sudden", "recurring"]); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--mults", type=float, nargs="+", default=[2, 8]); ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--n_per_period", type=int, default=800); ap.add_argument("--eval_per_class", type=int, default=50)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    s = build_email_stream(a.parsed, T, 50)
    clf = CachedClassifier(make_backend(a.backend, a.model, not a.no_4bit),
                           cache_path=os.path.join(a.out, f"cache_{a.backend}_{a.model.replace('/', '_')}.pkl"), batch_size=a.batch_size)
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=2)
    pred_path, meta_path = os.path.join(a.out, "predictions.csv"), os.path.join(a.out, "run_meta.csv")
    done = set()
    if os.path.exists(meta_path):
        m0 = pd.read_csv(meta_path); done = set(zip(m0.scenario, m0.policy, m0.seed))
    sched_log = {}
    for scn in a.scenarios:
        for seed in a.seeds:
            st = make_stream(s, scn, a.n_per_period, a.eval_per_class, seed)
            c, nz = period_stats(st)
            specs = [dict(name="zs", schedule=[]), dict(name="static", schedule=[]),
                     dict(name="oracle", schedule=[ch + 1 for ch in CHANGES[scn] if ch + 1 < T]),
                     dict(name="recent_R1", schedule=periodic_schedule(T, 1))]
            for m in a.mults:
                sch, traj = dtr_schedule(c, nz, m); n = len(sch)
                specs += [dict(name=f"dtr_m{m:g}", schedule=sch), dict(name=f"even_m{m:g}", schedule=even_schedule(T, n)),
                          dict(name=f"randtrig_m{m:g}", schedule=random_schedule(T, n, seed))]
            sched_log[f"{scn}_seed{seed}"] = {sp["name"]: sp["schedule"] for sp in specs}
            json.dump(sched_log, open(os.path.join(a.out, "schedules.json"), "w"), indent=1)
            for spec in specs:
                if (scn, spec["name"], seed) in done:
                    continue
                t0 = time.time(); p, m = run_policy(clf, st, spec, a.k, seed, 0, "evalset")
                p.insert(0, "scenario", scn); m = dict(scenario=scn, **m, seconds=round(time.time() - t0, 1))
                p.to_csv(pred_path, mode="a", header=not os.path.exists(pred_path), index=False)
                pd.DataFrame([m]).to_csv(meta_path, mode="a", header=not os.path.exists(meta_path), index=False)
                print(f"done {scn} {spec['name']} seed={seed} sched={spec['schedule']} used={m['labels_used']} | {m['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
