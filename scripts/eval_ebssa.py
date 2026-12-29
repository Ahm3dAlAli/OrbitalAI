#!/usr/bin/env python3
"""External validation of the frozen OrbitSight detector on EBSSA.

DUAL METRIC (EBSSA labels are object CENTROIDS, not boxes):
  (1) centroid-distance detection  [PRIMARY, box-synthesis-free]
      A prediction is a hit if its center is within --radius px of a GT centroid.
      This is faithful to EBSSA's native labels and cannot be gamed by box size.
  (2) box-IoU@0.5                   [SECONDARY, disclosed]
      Challenge-style AP@0.5 using the SYNTHESIZED fixed GT boxes from
      convert_ebssa.py (--box-size). Comparable to the challenge numbers, but
      the box size is an assumption and is reported as such.

Sensor resolution is taken from the per-recording manifest (`_resolution.json`,
authoritative EBSSA xMax/yMax), NOT the name token — EBSSA DAVIS is 240x180,
which differs from the challenge DAVIS (346x260).

Usage:
  python3 scripts/eval_ebssa.py --conv-dir ebssa/converted --model models/g192_ctx_v2.pt
  python3 scripts/eval_ebssa.py --conv-dir ebssa/converted --model models/g192_ctx_v2.pt \
      --only SL14RB_leap_1933_davis_td --radius 10 --thresh 0.3
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orbitsight import data as D
from orbitsight.config import DEFAULT_CONFIG, Sensor
from scripts.ttl_reward_probe import load_model
from scripts.ttl_grpo_adapt import predict_sequence, score_ap50, Adapter


def load_centroids(path):
    """`<rec>_centroids.txt` -> {window_start_us: [(cx_px, cy_px), ...]}"""
    cen = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ws = int(r["window_start_timestamp_us"])
            cen.setdefault(ws, []).append((float(r["center_x"]), float(r["center_y"])))
    return cen


def score_centroid(preds, cen, sn, radius_px):
    """AP + P/R/F1 by centroid distance. preds: (ws, conf, (cxn,cyn,bwn,bhn))
    in [0,1] normalized coords; cen: {ws: [(cx_px, cy_px)]}."""
    n_gt = sum(len(v) for v in cen.values())
    used = {ws: set() for ws in cen}
    items = []
    for ws, conf, box in sorted(preds, key=lambda r: -r[1]):
        px, py = box[0] * sn.width, box[1] * sn.height
        tp = 0
        if ws in cen:
            best, bd = None, 1e9
            for j, (gx, gy) in enumerate(cen[ws]):
                if j in used[ws]:
                    continue
                d = float(np.hypot(px - gx, py - gy))
                if d < bd:
                    bd, best = d, j
            if best is not None and bd <= radius_px:
                tp = 1; used[ws].add(best)
        items.append((conf, tp))
    tp_total = sum(t for _, t in items)
    prec = tp_total / max(len(items), 1)
    rec = tp_total / max(n_gt, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    tp_c = fp_c = 0; prevr = 0.0; ap = 0.0
    for conf, tp in sorted(items, key=lambda r: -r[0]):
        tp_c += tp; fp_c += (1 - tp)
        p = tp_c / max(tp_c + fp_c, 1); r = tp_c / max(n_gt, 1)
        ap += p * (r - prevr); prevr = r
    return dict(AP=ap, P=prec, R=rec, F1=f1, dets=len(items), gt=n_gt)


def eval_recording(key, conv_dir, model, c, adapter, thresh, radius):
    grid, tbins, ctx = c["grid"], c["tbins"], c.get("context", 0)
    cfg = DEFAULT_CONFIG
    man = json.load(open(os.path.join(conv_dir, "_resolution.json")))
    w, h = man[key]["res"]
    sn = Sensor("EBSSA", int(w), int(h))

    ev = D.Events.from_npy(os.path.join(conv_dir, f"{key}_labeled_events.npy"))
    wins = D.make_window_grid(ev.t, cfg.window_us)

    gt_boxes = {int(ws): (cx, cy, bw, bh) for ws, we, cx, cy, bw, bh in
                D.load_gt_boxes(os.path.join(conv_dir, f"{key}{D.GT_SUFFIX}"))}
    cen = load_centroids(os.path.join(conv_dir, f"{key}_centroids.txt"))

    preds = predict_sequence(model, adapter, ev, wins, sn, grid, tbins, ctx, cfg, thresh)
    box = score_ap50(preds, gt_boxes, sn)          # secondary: box-IoU@0.5
    ctr = score_centroid(preds, cen, sn, radius)   # primary: centroid distance
    return sn, box, ctr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", required=True, help="output dir of convert_ebssa.py")
    ap.add_argument("--model", default="models/g192_ctx_v2.pt")
    ap.add_argument("--only", default=None, help="evaluate a single recording key")
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--radius", type=float, default=10.0,
                    help="centroid-distance hit radius in px (PRIMARY metric)")
    ap.add_argument("--out", default=None, help="write per-recording JSON here")
    args = ap.parse_args()

    model, c = load_model(args.model, "cpu")
    for p in model.parameters():
        p.requires_grad_(False)
    in_ch = c["tbins"] * 2 + (2 if c.get("time_surface") else 0) + (2 if c.get("motion_comp") else 0)
    adapter = Adapter(in_ch)   # identity = FROZEN baseline (no adaptation)

    man = json.load(open(os.path.join(args.conv_dir, "_resolution.json")))
    keys = [args.only] if args.only else [k for k, v in man.items()
                                          if v.get("labelled") and v.get("gt_boxes", 0) > 0]
    print(f"[eval] {len(keys)} labelled recording(s)  model={args.model}  "
          f"thresh={args.thresh}  radius={args.radius}px")
    print(f"{'recording':42s} {'res':>9s} | {'centroid: AP   P    R    F1':28s} | "
          f"{'box-IoU: AP   P    R    F1':26s}")

    results = {}
    cA = cP = cR = cF = bA = bP = bR = bF = 0.0
    for k in keys:
        try:
            sn, box, ctr = eval_recording(k, args.conv_dir, model, c, adapter,
                                          args.thresh, args.radius)
        except Exception as e:
            print(f"{k:42s}  !! {type(e).__name__}: {e}")
            results[k] = {"error": f"{type(e).__name__}: {e}"}
            continue
        results[k] = {"res": [sn.width, sn.height], "centroid": ctr, "box_iou": box}
        print(f"{k:42s} {sn.width:4d}x{sn.height:<4d} | "
              f"{ctr['AP']:.3f} {ctr['P']:.3f} {ctr['R']:.3f} {ctr['F1']:.3f}        | "
              f"{box['AP']:.3f} {box['P']:.3f} {box['R']:.3f} {box['F1']:.3f}")
        cA += ctr['AP']; cP += ctr['P']; cR += ctr['R']; cF += ctr['F1']
        bA += box['AP']; bP += box['P']; bR += box['R']; bF += box['F1']

    n = sum(1 for v in results.values() if "error" not in v)
    if n:
        print("-" * 110)
        print(f"{'MEAN over '+str(n)+' recordings':42s} {'':9s} | "
              f"{cA/n:.3f} {cP/n:.3f} {cR/n:.3f} {cF/n:.3f}        | "
              f"{bA/n:.3f} {bP/n:.3f} {bR/n:.3f} {bF/n:.3f}")
        results["_mean"] = {"n": n,
                            "centroid": dict(AP=cA/n, P=cP/n, R=cR/n, F1=cF/n),
                            "box_iou": dict(AP=bA/n, P=bP/n, R=bR/n, F1=bF/n)}
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)
        print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()
