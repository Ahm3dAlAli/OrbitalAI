#!/usr/bin/env python3
"""Experiment PROPOSER for the DVX autoresearch loop.

Reads the ledger (past experiments + their AP) and *generates the next
experiments to run* — the "come up with experiments" engine. It encodes the
DVX lever space + rationale, learns from what has already helped/hurt, avoids
repeats, and escalates: single levers first, then combine the winners, then
stop when a round yields nothing new (convergence).

Output: JSON list of {track,id,flags,epochs,patience,why} on stdout. The loop
driver launches these onto free GPUs.

Findings baked in from the ledger so far (the loop updates these as it learns):
  * DIoU size loss (--iou-size) UNDERPERFORMS L1 in our harness (0.50 vs 0.65)
    -> excluded from the base; only revisited if explicitly re-enabled.
  * L1 grid-256 hard-neg is the Stars3 base (ref 0.651, target 0.677).
  * grid-192 ctx-3 + coasting is the Thuraya3 base (ref 0.455 raw, target 0.534).
"""
import json, os, sys, re

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "ledger.jsonl")

TARGET = {"stars3": 0.677, "thuraya3": 0.534}
# Candidate single levers per track, each with a short hypothesis.
LEVERS = {
    "S": [  # Stars3 — grid-256 L1 hard-neg base (small dim objects in a star field)
        ("minrad2", "--min-radius 2",   "bigger heatmap floor for tiny objects"),
        ("minrad3", "--min-radius 3",   "even larger floor — dim/small RSOs"),
        ("motion",  "--motion-comp",    "subtract star-field motion residual"),
        ("tsurf",   "--time-surface",   "time-surface voxel encoding"),
        ("hn3",     "--hard-neg 3.0",   "stronger star-FP suppression"),
        ("dvxw4",   "--dvx-weight 4.0", "upweight DVX sampling further"),
        ("inject",  "--inject --inject-p 0.5", "domain-randomization injection"),
    ],
    "T": [  # Thuraya3 — grid-192 ctx-3 + coasting base (dim, low recall)
        ("inject",  "--inject --inject-p 0.5", "inject dim synthetic objects"),
        ("dimw",    "--dim-weight 0.5", "upweight sparse/dim windows"),
        ("tbins9",  "--tbins 9",        "finer temporal binning for dim streaks"),
        ("hn2",     "--hard-neg 2.0",   "suppress background-star FPs"),
        ("minrad2", "--min-radius 2",   "heatmap floor for dim objects"),
    ],
}
SENSOR = {"S": "stars3", "T": "thuraya3"}
EPOCHS, PATIENCE = 100, 15
MAX_PROPOSE = 4          # cap experiments emitted per call


def load():
    if not os.path.exists(LEDGER):
        return []
    return [json.loads(l) for l in open(LEDGER) if l.strip()]


def norm(flags):
    return " ".join(sorted(flags.split())) if flags else ""


def main():
    rows = load()
    PLUMBING = {"val2", "val_l1", "s_minrad2"}          # broken / plumbing-era runs
    done = [r for r in rows if r.get("status") == "done"]
    running = [r for r in rows if r.get("status") == "running"]

    def valid_L1(r):
        # a real experiment in the current L1 regime (DIoU excluded, non-zero, not plumbing)
        if r["id"] in PLUMBING or "--iou-size" in r.get("flags", ""):
            return False
        if r.get("status") == "running":
            return True
        return r.get("status") == "done" and \
            ((r.get("stars3") or 0) > 0 or (r.get("thuraya3") or 0) > 0)

    tried = {norm(r.get("flags", "")) for r in rows if valid_L1(r)}
    proposals = []

    for track in ("S", "T"):
        sensor = SENSOR[track]
        # best AP achieved so far on this track (valid L1 done runs only)
        track_done = [r for r in done if r.get("track") == track and valid_L1(r)]
        best_ap = max([r.get(sensor) or 0 for r in track_done], default=0.0)
        best_row = max(track_done, key=lambda r: r.get(sensor) or 0, default=None)
        best_flags = norm(best_row["flags"]) if best_row else ""

        # 1) ensure the plain L1 base is measured (no extra levers)
        if "" not in tried:
            proposals.append({"track": track, "id": f"{track.lower()}l_base",
                              "flags": "", "epochs": EPOCHS, "patience": PATIENCE,
                              "why": f"measure L1 base for {sensor} (target {TARGET[sensor]})"})

        # 2) untried single levers (build on the plain base)
        winners = []   # levers that beat base, for later combination
        base_ap = next((r.get(sensor) or 0 for r in track_done
                        if norm(r["flags"]) == ""), best_ap)
        for key, flag, why in LEVERS[track]:
            nf = norm(flag)
            if nf in tried:
                # record if this single lever was a winner
                r = next((x for x in track_done if norm(x["flags"]) == nf), None)
                if r and (r.get(sensor) or 0) > base_ap + 1e-6:
                    winners.append((key, flag, (r.get(sensor) or 0) - base_ap))
                continue
            proposals.append({"track": track, "id": f"{track.lower()}l_{key}",
                              "flags": flag, "epochs": EPOCHS, "patience": PATIENCE,
                              "why": f"{sensor}: {why} (base {base_ap:.3f} -> beat {TARGET[sensor]})"})

        # 3) if singles are exhausted, combine the top-2 winners
        untried_singles = [1 for k, f, w in LEVERS[track] if norm(f) not in tried]
        if not untried_singles and len(winners) >= 2:
            winners.sort(key=lambda t: -t[2])
            (k1, f1, _), (k2, f2, _) = winners[0], winners[1]
            combo = norm(f1 + " " + f2)
            if combo not in tried:
                proposals.append({"track": track, "id": f"{track.lower()}l_{k1}_{k2}",
                                  "flags": f"{f1} {f2}", "epochs": EPOCHS,
                                  "patience": PATIENCE,
                                  "why": f"{sensor}: combine top winners {k1}+{k2}"})

    # convergence note (for the driver to decide when to stop)
    meta = {"proposals": proposals[:MAX_PROPOSE],
            "n_done": len(done), "n_running": len(running),
            "converged": len(proposals) == 0}
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
