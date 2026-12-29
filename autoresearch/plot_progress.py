#!/usr/bin/env python3
"""Plot the DVX autoresearch progress:
  (left)  per-experiment training curves — val loss vs epoch
  (right) accuracy (AP@0.5) per experiment vs the deployed baselines

Data sources (both local): autoresearch/plotdata/curves.txt (epoch lines pulled
from the rolf logs) and autoresearch/ledger.jsonl (AP of finished runs).
Refresh curves.txt with the ssh grep in the harness, then re-run this.
"""
import json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CURVES = os.path.join(HERE, "plotdata", "curves.txt")
LEDGER = os.path.join(HERE, "ledger.jsonl")
OUT = os.path.join(HERE, "plotdata", "progress.png")

EP = re.compile(r"\[ep\s+(\d+)/\d+\]\s+train=([0-9.]+)\s+val=([0-9.]+)\s+\(hm\s+([0-9.]+)\)")

# ── parse per-experiment epoch curves ───────────────────────────────────────
curves, cur = {}, None
for line in open(CURVES):
    if line.startswith("### "):
        cur = line[4:].strip(); curves[cur] = []
    else:
        m = EP.search(line)
        if m and cur:
            ep, tr, val, hm = int(m[1]), float(m[2]), float(m[3]), float(m[4])
            curves[cur].append((ep, tr, val, hm))
curves = {k: v for k, v in curves.items() if v}

# ── ledger AP (finished/reference/baseline rows) ────────────────────────────
rows = [json.loads(l) for l in open(LEDGER) if l.strip()]
BASE_S, BASE_T = 0.677, 0.534

fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5.5))

# LEFT: val-loss learning curves, one line per running/finished experiment
for name, pts in curves.items():
    eps = [p[0] for p in pts]; val = [p[2] for p in pts]
    axL.plot(eps, val, marker=".", ms=3, lw=1.6, label=f"{name} (ep{eps[-1]}, val={val[-1]:.3f})")
axL.set_xlabel("epoch"); axL.set_ylabel("validation loss")
axL.set_title("Training curves — val loss vs epoch (per experiment)")
axL.grid(alpha=0.3); axL.legend(fontsize=8, loc="upper right")

# RIGHT: staircase — accuracy vs experiment iteration, per track.
# Each experiment is a point; steps-post connects them (horizontal then vertical
# jump), so you see exactly where an experiment raised/dropped the accuracy.
SKIP = {"val2", "s_minrad2", "val_l1"}          # plumbing / crashed — not real experiments
exps = [r for r in rows if r.get("status") in ("done", "reference", "running")
        and r["id"] not in SKIP]
exps.sort(key=lambda r: (0 if r.get("status") == "reference" else 1, r.get("launched", "")))

def track_series(track, key):
    xs, ys, running = [], [], []
    for i, r in enumerate(exps):
        if r["track"] != track:
            continue
        if r.get("status") == "running":
            running.append((i, r["id"]))
        else:
            xs.append(i); ys.append(r.get(key) or 0.0)
    return xs, ys, running

for track, key, col, base, name in [("S", "stars3", "#3b7dd8", BASE_S, "Stars3"),
                                    ("T", "thuraya3", "#e0873b", BASE_T, "Thuraya3")]:
    xs, ys, running = track_series(track, key)
    if xs:
        axR.step(xs, ys, where="post", color=col, lw=2, marker="o", ms=7, label=f"{name} AP")
        for x, y in zip(xs, ys):
            axR.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8, color=col)
    axR.axhline(base, ls="--", color=col, lw=1.2, alpha=0.7)
    axR.text(len(exps) - 0.5, base, f" {name} baseline {base}", va="bottom",
             ha="right", fontsize=7.5, color=col)
    for x, rid in running:                       # pending confirm runs
        axR.scatter([x], [base], marker="x", s=60, color=col, alpha=0.6)
        axR.annotate("running", (x, base), textcoords="offset points",
                     xytext=(0, -12), ha="center", fontsize=7, color=col, style="italic")

axR.set_xticks(range(len(exps)))
axR.set_xticklabels([r["id"] for r in exps], rotation=30, ha="right", fontsize=8)
axR.set_xlabel("experiment iteration →")
axR.set_ylabel("AP@0.5"); axR.set_ylim(0, 0.8)
axR.set_title("Accuracy staircase — where we stand vs baseline")
axR.grid(alpha=0.3, axis="y"); axR.legend(fontsize=8, loc="lower right")

plt.tight_layout()
plt.savefig(OUT, dpi=130)
print(f"saved {OUT}")
print(f"experiments with curves: {list(curves)}")
