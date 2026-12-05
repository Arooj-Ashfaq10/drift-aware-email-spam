"""Checks that reading the shared examples once (share_prefix=True) gives the same answers as the plain full-prompt path.
usage: python tests/check_hur_prefix.py MODEL [parsed.csv.gz]   (with the parsed TREC file: real emails, 15 examples)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import reproduce_hur as h
model = sys.argv[1]
if len(sys.argv) > 2:
    from src.email_data import build_email_stream
    from src.strategies import window
    S = build_email_stream(sys.argv[2], 12, 50); ex, _, _ = h.select_email(window(S, 0), 15, 0); T = S[(S.period == 3) & S.evalset].msg_text.tolist()
else:
    ex = [("win a free prize now", 1), ("see you at five", 0), ("cheap pills", 1)]; T = ["hello", "free cash " * 30, "lunch?", "call 0800 now to claim", "x" * 200, "meeting moved to 3pm", "a"]
A = h.JsonLLM(model, 16, False); a = A.run("email", ex, T); A.share_prefix = True; b = A.run("email", ex, T)
d = np.abs(a.logodds - b.logodds)
print(f"n={len(T)} same label {np.mean(a.json_label == b.json_label):.3f} | same spam_score {np.mean(np.isclose(a.spam_score, b.spam_score)):.3f} | parsed {a.parsed.mean():.2f}/{b.parsed.mean():.2f} | "
      f"log-odds difference max {d.max():.4f} mean {d.mean():.4f} | correlation {np.corrcoef(a.logodds, b.logodds)[0, 1] if a.logodds.std() else float('nan'):.5f}")
