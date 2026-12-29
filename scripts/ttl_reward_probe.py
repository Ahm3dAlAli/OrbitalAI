#!/usr/bin/env python3
"""Appendix-A Stage 1: does the label-free reward rank candidate boxes by IoU?

The GRPO test-time-adaptation design (Appendix A) rests on one empirical claim:
a reward computed *without labels* correlates with detection quality. If it does
not, GRPO cannot help. This probe tests that claim on a labelled Phase 1
sequence — labels are used ONLY to score the correlation, never to adapt.

For each window that has a GT box, we take the model's top-K heatmap peaks as
candidate boxes and, per candidate, compute:
  - score      : the heatmap confidence (what the model already uses)
  - r_events   : in-box event-density contrast  (label-free)
  - r_peakshape: local heatmap sharpness around the peak (label-free)
and compare each against the true IoU with the GT box.

Reported:
  - Spearman corr(signal, IoU) for each signal across all candidates
  - mean IoU of the candidate picked by each signal vs. random vs. oracle

Usage:
  python3 scripts/ttl_reward_probe.py \
      --data-dir OrbitSight_Dataset/Testing_sets \
      --sequence DVX_Filtered_Thuraya3_32404_2025-01-20-20-02-43 \
      --model models/g192_ctx_v2.pt --topk 8
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orbitsight import data as D
from orbitsight.config import DEFAULT_CONFIG, sensor_for_sequence
from orbitsight.evt_model import voxelize
from orbitsight.evt_centernet import EventCenterNet, decode_peaks


def load_model(path, device):
    b = torch.load(path, map_location="cpu", weights_only=False)
    c = b["cfg"]
    m = EventCenterNet(grid=c["grid"], patch=c["patch"], tbins=c["tbins"],
                       dim=c["dim"], hm_div=c["hm_div"],
                       enc_layers=c.get("enc_layers", 3), variant=c["variant"],
                       time_surface=c.get("time_surface", False),
                       motion_comp=c.get("motion_comp", False),
                       siem=c.get("siem", False), awm=c.get("awm", False))
    m.load_state_dict(b["state_dict"]); m.eval().to(device)
    return m, c


def iou_xywh(a, b):
    """IoU of two boxes in (cx, cy, w, h), normalized coords."""
    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(ix2-ix1, 0.0), max(iy2-iy1, 0.0)
    inter = iw*ih
    ua = max(ax2-ax1, 0.0)*max(ay2-ay1, 0.0) + max(bx2-bx1, 0.0)*max(by2-by1, 0.0) - inter
    return inter/ua if ua > 0 else 0.0


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def event_density_contrast(ex, ey, W, H, box):
    """Label-free r_events: event density inside the box vs. the whole frame.
    box = (cx, cy, w, h) normalized. Real objects concentrate events."""
    cx, cy, bw, bh = box
    x1, x2 = (cx-bw/2)*W, (cx+bw/2)*W
    y1, y2 = (cy-bh/2)*H, (cy+bh/2)*H
    area_box = max((x2-x1)*(y2-y1), 1.0)
    inb = np.count_nonzero((ex >= x1) & (ex < x2) & (ey >= y1) & (ey < y2))
    dens_box = inb / area_box
    dens_all = len(ex) / (W*H) + 1e-9
    return float(np.log1p(dens_box / dens_all))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--model", default="models/g192_ctx_v2.pt")
    ap.add_argument("--topk", type=int, default=8, help="candidates per window")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-windows", type=int, default=400)
    args = ap.parse_args()

    cfg = DEFAULT_CONFIG
    dev = args.device
    model, c = load_model(args.model, dev)
    grid, tbins, ctx = c["grid"], c["tbins"], c.get("context", 0)

    sn = sensor_for_sequence(args.sequence)
    ev = D.Events.from_npy(D.find_event_file(args.data_dir, args.sequence))
    gt_path = os.path.join(args.data_dir, args.sequence + D.GT_SUFFIX)
    gts = {int(ws): (cx, cy, w, h) for ws, we, cx, cy, w, h in D.load_gt_boxes(gt_path)}
    wins = D.make_window_grid(ev.t, cfg.window_us)
    wins = [w for w in wins if w.start_us in gts]
    if args.max_windows:
        wins = wins[:args.max_windows]
    print(f"[probe] {args.sequence}  sensor={sn.name} {sn.width}x{sn.height}  "
          f"GT windows={len(wins)}  topk={args.topk}")

    rows = []  # (score, r_events, iou) per candidate
    per_win = []  # list of dicts with candidate arrays, for pick metrics
    for w in wins:
        ws, we = w.start_us, w.end_us
        lo, hi = w.lo, w.hi
        if ctx > 0:
            lo = int(np.searchsorted(ev.t, ws - ctx*cfg.window_us, "left"))
            hi = int(np.searchsorted(ev.t, we + ctx*cfg.window_us, "left"))
        vox = voxelize(ev.x[lo:hi], ev.y[lo:hi], ev.pol[lo:hi], ev.t[lo:hi],
                       ws, we, sn.width, sn.height, grid, tbins)
        x = torch.from_numpy(vox[None]).float().to(dev)
        with torch.no_grad():
            hm, wh, off = model(x)
        cand = decode_peaks(hm.cpu(), wh.cpu(), off.cpu(), topk=args.topk)[0]
        # events strictly inside the core window, for the density reward
        cl = int(np.searchsorted(ev.t, ws, "left")); ch = int(np.searchsorted(ev.t, we, "left"))
        ex, ey = ev.x[cl:ch], ev.y[cl:ch]
        gcx, gcy, gw, gh = gts[ws]
        gtn = (gcx/sn.width, gcy/sn.height, gw/sn.width, gh/sn.height)
        scores, revs, ious = [], [], []
        for s, px, py, pw, ph in cand:
            box = (px, py, pw, ph)
            scores.append(s)
            revs.append(event_density_contrast(ex, ey, sn.width, sn.height, box))
            ious.append(iou_xywh(box, gtn))
        rows.extend(zip(scores, revs, ious))
        per_win.append({"score": np.array(scores), "rev": np.array(revs),
                        "iou": np.array(ious)})

    arr = np.array(rows)  # (N, 3)
    sc, rv, io = arr[:, 0], arr[:, 1], arr[:, 2]
    print(f"\n[probe] candidates={len(arr)}  mean IoU(all)={io.mean():.3f}  "
          f"frac IoU>=0.5={np.mean(io >= 0.5):.3f}")
    print("\n  Spearman corr with true IoU (higher = more useful, label-free):")
    print(f"    heatmap score   : {spearman(sc, io):+.3f}   (baseline, model already uses)")
    print(f"    r_events (dens) : {spearman(rv, io):+.3f}   (label-free reward term)")
    # combined simple reward
    def z(a):
        return (a - a.mean())/(a.std()+1e-9)
    comb = z(sc) + z(rv)
    print(f"    score + r_events: {spearman(comb, io):+.3f}   (z-sum)")

    # per-window pick quality: which signal picks the best candidate?
    def pick_iou(key):
        vals = []
        for pw in per_win:
            if key == "random":
                vals.append(pw["iou"][len(pw["iou"])//2])  # mid as proxy-random
            elif key == "oracle":
                vals.append(pw["iou"].max())
            else:
                j = int(np.argmax(pw[key]))
                vals.append(pw["iou"][j])
        return float(np.mean(vals))
    print("\n  Mean IoU of the candidate each signal PICKS per window:")
    print(f"    by heatmap score : {pick_iou('score'):.3f}")
    print(f"    by r_events      : {pick_iou('rev'):.3f}")
    print(f"    random candidate : {pick_iou('random'):.3f}")
    print(f"    oracle (best)    : {pick_iou('oracle'):.3f}")
    print("\n[probe] Interpretation: if a label-free signal's corr > 0 and its "
          "picked-IoU beats random, the reward carries usable signal for GRPO.")


if __name__ == "__main__":
    main()
