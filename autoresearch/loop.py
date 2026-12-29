#!/usr/bin/env python3
"""One autonomous iteration of the DVX autoresearch loop.

  1. poll finished runs into the ledger
  2. refresh the training-curve + accuracy-staircase graph
  3. ask the proposer for the next experiments (evidence-driven)
  4. launch them onto free rolf GPUs (dispatch skips repeats / waits if none free)
  5. print a summary + convergence status

Designed to be called repeatedly (each call = short ssh polls, robust against
rolf's auth throttle). The main loop schedules wake-ups to re-invoke it.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(*args, **kw):
    return subprocess.run(args, cwd=os.path.dirname(HERE), text=True,
                          capture_output=True, **kw)


def main():
    print("── autoresearch iteration ──")
    if os.path.exists(os.path.join(HERE, "STOP")):
        print("[loop] STOP sentinel present — loop disabled, launching nothing.")
        return
    # 1) poll
    p = run(PY, "autoresearch/dispatch.py", "poll")
    print(p.stdout.strip() or "[poll] (nothing)")

    # 2) refresh graph (best-effort; needs ssh for curves)
    ssh_curves = (
        "cd /home/user/alali/OrbitalAI/OrbitalAI/autoresearch/logs; "
        "for f in *.log; do id=${f%.log}; echo \"### $id\"; "
        "grep -E '^\\[ep ' \"$f\" 2>/dev/null; done"
    )
    c = subprocess.run(["ssh", "rolf", ssh_curves], text=True, capture_output=True)
    if "### " in c.stdout:            # got log data (grep exit-1 on no-match is fine)
        open(os.path.join(HERE, "plotdata", "curves.txt"), "w").write(c.stdout)
        run(PY, "autoresearch/plot_progress.py")
        print("[graph] refreshed")
    else:
        print("[graph] skipped (ssh unavailable)")

    # 3) propose
    pr = run(PY, "autoresearch/propose.py")
    try:
        plan = json.loads(pr.stdout)
    except Exception:
        print("[propose] failed:", pr.stdout, pr.stderr); return
    props = plan["proposals"]
    print(f"[propose] {len(props)} candidate(s); "
          f"done={plan['n_done']} running={plan['n_running']} "
          f"converged={plan['converged']}")
    for e in props:
        print(f"    - {e['id']} [{e['track']}] {e['flags'] or '(base)'} :: {e['why']}")

    if plan["converged"]:
        print("[loop] CONVERGED — no new experiments to propose. Stopping.")
        return

    # 4) launch (dispatch grabs a free GPU per call, or waits)
    launched = 0
    for e in props:
        out = run(PY, "autoresearch/dispatch.py", "launch", e["track"], e["id"],
                  e["flags"], "--epochs", str(e["epochs"]),
                  "--patience", str(e["patience"])).stdout.strip()
        print("   ", out.splitlines()[-1] if out else "(no output)")
        if out.startswith("[launch]"):
            launched += 1
    print(f"[loop] launched {launched} this iteration")

    # 5) current standing
    s = run(PY, "autoresearch/dispatch.py", "status")
    print(s.stdout.strip())


if __name__ == "__main__":
    main()
