#!/usr/bin/env python3
"""Mac-side dispatcher for the DVX autoresearch loop.

Runs experiments on the rolf GPU box over ssh, one per free GPU, in the
background (nohup), and maintains an append-only JSONL ledger.  The LLM loop
(or a human) calls these subcommands:

    dispatch.py gpus                       # show rolf GPU free/used
    dispatch.py launch S s_minrad2 "--min-radius 2"   [--epochs 40]
    dispatch.py poll                       # collect finished runs into ledger
    dispatch.py status                      # champions + running/queued summary

Design mirrors karpathy/autoresearch: FROZEN measurement (dvx_exp.sh + evaluate.py),
mutable "idea" = the train-flag string.  The ledger is the searchable history;
git commits of ledger.jsonl are the durable experiment record.
"""
import argparse, json, subprocess, sys, time, os

ROLF = "rolf"
REPO = "/home/user/alali/OrbitalAI/OrbitalAI"
HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "ledger.jsonl")
LOGDIR = f"{REPO}/autoresearch/logs"

# Baseline champions to beat (from results.json / dvx_levers). A candidate is a
# "keep" only if it beats one of these on its target sensor.
BASELINE = {"stars3": 0.677, "thuraya3": 0.534}
GPU_FREE_MIB = 2500     # a GPU with less than this used is considered free


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, text=True, capture_output=True, **kw)


def rolf(cmd):
    return sh(f"ssh {ROLF} {json.dumps(cmd)}")


def read_ledger():
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER) as f:
        return [json.loads(l) for l in f if l.strip()]


def append_ledger(row):
    with open(LEDGER, "a") as f:
        f.write(json.dumps(row) + "\n")


def rewrite_ledger(rows):
    with open(LEDGER, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def gpu_usage():
    """List of (index, mem_used_mib, util_pct) for rolf GPUs."""
    r = rolf("nvidia-smi --query-gpu=index,memory.used,utilization.gpu "
             "--format=csv,noheader,nounits")
    out = []
    for line in r.stdout.strip().splitlines():
        i, mem, util = [x.strip() for x in line.split(",")]
        out.append((int(i), int(mem), int(util)))
    return out


def busy_gpus(ledger):
    return {r["gpu"] for r in ledger if r.get("status") == "running"}


def pick_gpu(ledger):
    claimed = busy_gpus(ledger)
    free = [(mem, i) for i, mem, util in gpu_usage()
            if mem < GPU_FREE_MIB and i not in claimed]
    free.sort()
    return free[0][1] if free else None


def cmd_gpus(_):
    claimed = busy_gpus(read_ledger())
    for i, mem, util in gpu_usage():
        tag = "  <- running our exp" if i in claimed else \
              ("  FREE" if mem < GPU_FREE_MIB else "")
        print(f"GPU {i}: {mem:>6} MiB used, {util:>3}% util{tag}")


def cmd_launch(a):
    # keep rolf code current (fast, idempotent)
    for d in ("scripts", "orbitsight"):
        sh(f"rsync -az --delete --exclude=__pycache__ --exclude='*.pyc' "
           f"{HERE}/../{d}/ {ROLF}:{REPO}/{d}/")
    sh(f"rsync -az {HERE}/../Dataloader/*.py {ROLF}:{REPO}/Dataloader/")
    sh(f"rsync -az --exclude=logs {HERE}/ {ROLF}:{REPO}/autoresearch/")
    rolf(f"mkdir -p {LOGDIR}")

    ledger = read_ledger()
    if any(r["id"] == a.id and r["status"] in ("running", "done") for r in ledger):
        print(f"[skip] {a.id} already in ledger"); return
    gpu = pick_gpu(ledger)
    if gpu is None:
        print("[wait] no free GPU right now — try poll then launch again"); return

    log = f"{LOGDIR}/{a.id}.log"
    inner = (f"cd {REPO} && CUDA_VISIBLE_DEVICES={gpu} EXP_ID={a.id} "
             f"TRACK={a.track} EPOCHS={a.epochs} PATIENCE={a.patience} "
             f"FLAGS={json.dumps(a.flags)} bash autoresearch/dvx_exp.sh "
             f"> {log} 2>&1; echo EXITCODE=$? >> {log}")
    rolf(f"nohup bash -lc {json.dumps(inner)} >/dev/null 2>&1 &")
    row = {"id": a.id, "track": a.track, "flags": a.flags, "gpu": gpu,
           "epochs_budget": a.epochs, "status": "running", "log": log,
           "launched": time.strftime("%Y-%m-%d %H:%M:%S")}
    append_ledger(row)
    print(f"[launch] {a.id} track={a.track} gpu={gpu} flags='{a.flags}'")


def cmd_poll(_):
    ledger = read_ledger()
    changed = False
    for r in ledger:
        if r.get("status") != "running":
            continue
        res = rolf(f"cat {r['log']} 2>/dev/null")
        txt = res.stdout
        result_line = next((l for l in txt.splitlines() if l.startswith("RESULT ")), None)
        if result_line:
            data = json.loads(result_line[len("RESULT "):])
            r.update(data); r["status"] = "done"
            r["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            changed = True
            print(f"[done] {r['id']}: Stars3={data['stars3']} "
                  f"Thuraya3={data['thuraya3']} (raw {data['thuraya3_raw']}/"
                  f"coast {data['thuraya3_coast']})")
        elif "EXITCODE=" in txt:
            r["status"] = "crash"
            r["tail"] = "\n".join(txt.splitlines()[-8:])
            changed = True
            print(f"[crash] {r['id']} — see {r['log']}")
    if changed:
        rewrite_ledger(ledger)
    else:
        print("[poll] no state changes")


def cmd_status(_):
    ledger = read_ledger()
    done = [r for r in ledger if r.get("status") == "done"]
    best_s = max([BASELINE["stars3"]] + [r["stars3"] for r in done], default=0)
    best_t = max([BASELINE["thuraya3"]] + [r["thuraya3"] for r in done], default=0)
    print(f"champions:  Stars3 {best_s:.4f} (base 0.677)   "
          f"Thuraya3 {best_t:.4f} (base 0.534)")
    proj = (0.891 + 0.783 + best_s + best_t) / 4
    print(f"projected 4-sensor mAP if both routed: {proj:.4f} (current 0.721)\n")
    for st in ("running", "done", "crash"):
        rows = [r for r in ledger if r.get("status") == st]
        if not rows:
            continue
        print(f"— {st} ({len(rows)}) —")
        for r in rows:
            if st == "done":
                flag = ""
                if r["stars3"] > BASELINE["stars3"]: flag += " ★S"
                if r["thuraya3"] > BASELINE["thuraya3"]: flag += " ★T"
                print(f"  {r['id']:<18} S={r['stars3']:.4f} T={r['thuraya3']:.4f}{flag}  "
                      f"[{r['track']}] {r['flags']}")
            else:
                print(f"  {r['id']:<18} gpu={r.get('gpu','?')} [{r.get('track','?')}] {r.get('flags','')}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gpus").set_defaults(fn=cmd_gpus)
    sub.add_parser("poll").set_defaults(fn=cmd_poll)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    l = sub.add_parser("launch")
    l.add_argument("track", choices=["S", "T"])
    l.add_argument("id")
    l.add_argument("flags")
    l.add_argument("--epochs", type=int, default=40)
    l.add_argument("--patience", type=int, default=8)
    l.set_defaults(fn=cmd_launch)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
