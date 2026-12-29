#!/usr/bin/env python3
"""Diagnose why eval_ebssa scored zero on a recording: confidence distribution,
detection counts at several thresholds, and — crucially — in the GT windows,
how close the detector's peak is to the true object centroid (coordinate sanity).

Usage:
  python3 scripts/debug_ebssa.py --conv-dir ebssa/converted --key SL14RB_leap_1933_davis_td
"""
from __future__ import annotations
import argparse, csv, json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orbitsight import data as D
from orbitsight.config import DEFAULT_CONFIG, Sensor
from scripts.ttl_reward_probe import load_model
from scripts.ttl_grpo_adapt import predict_sequence, Adapter, heatmaps, vox_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="models/g192_ctx_v2.pt")
    args = ap.parse_args()
    cfg = DEFAULT_CONFIG

    model, c = load_model(args.model, "cpu")
    for p in model.parameters():
        p.requires_grad_(False)
    grid, tbins, ctx = c["grid"], c["tbins"], c.get("context", 0)
    in_ch = tbins*2 + (2 if c.get("time_surface") else 0) + (2 if c.get("motion_comp") else 0)
    ad = Adapter(in_ch)

    man = json.load(open(os.path.join(args.conv_dir, "_resolution.json")))
    w, h = man[args.key]["res"]; sn = Sensor("EBSSA", int(w), int(h))
    ev = D.Events.from_npy(os.path.join(args.conv_dir, f"{args.key}_labeled_events.npy"))
    wins = D.make_window_grid(ev.t, cfg.window_us)

    cen = {}
    for r in csv.DictReader(open(os.path.join(args.conv_dir, f"{args.key}_centroids.txt")),
                            delimiter="\t"):
        cen.setdefault(int(r["window_start_timestamp_us"]), []).append(
            (float(r["center_x"]), float(r["center_y"])))

    print(f"[dbg] {args.key}  res={w}x{h}  grid={grid}  windows={len(wins)}  gt_windows={len(cen)}")
    print(f"[dbg] event x-range [{ev.x.min():.0f},{ev.x.max():.0f}]  "
          f"y-range [{ev.y.min():.0f},{ev.y.max():.0f}]")

    # confidence distribution over a sample of windows
    step = max(1, len(wins)//300)
    maxs = []
    for wn in wins[::step]:
        vox = torch.from_numpy(vox_of(ev, wn, sn, grid, tbins, ctx, cfg)[None]).float()
        logit, _, _ = heatmaps(model, ad, vox)
        maxs.append(float(torch.sigmoid(logit).max()))
    maxs = np.array(maxs)
    print(f"[dbg] per-window max prob (n={len(maxs)}): "
          f"min={maxs.min():.3f} p50={np.median(maxs):.3f} p90={np.percentile(maxs,90):.3f} max={maxs.max():.3f}")

    for th in (0.05, 0.1, 0.2, 0.3):
        preds = predict_sequence(model, ad, ev, wins, sn, grid, tbins, ctx, cfg, th)
        in_gt = sum(1 for ws, _, _ in preds if ws in cen)
        print(f"[dbg] thresh={th:.2f}: dets={len(preds):4d}  of which in a GT window={in_gt}")

    # In each GT window: detector peak (any confidence) vs true centroid
    print("[dbg] --- GT windows: peak-vs-truth (px) ---")
    shown = 0
    for wn in wins:
        if wn.start_us not in cen or shown >= 12:
            continue
        vox = torch.from_numpy(vox_of(ev, wn, sn, grid, tbins, ctx, cfg)[None]).float()
        logit, whv, off = heatmaps(model, ad, vox)
        prob = torch.sigmoid(logit); H = prob.shape[-1]
        flat = prob.view(-1); i = int(torch.argmax(flat)); s = float(flat[i])
        cy, cx = divmod(i, H)
        ox = float(off.view(2, -1)[0, i]); oy = float(off.view(2, -1)[1, i])
        px = (cx+ox)/H*sn.width; py = (cy+oy)/H*sn.height
        gx, gy = cen[wn.start_us][0]
        d = float(np.hypot(px-gx, py-gy))
        print(f"   ws={wn.start_us}  peak_conf={s:.3f}  peak_px=({px:5.1f},{py:5.1f})  "
              f"gt=({gx:5.1f},{gy:5.1f})  dist={d:5.1f}px")
        shown += 1


if __name__ == "__main__":
    main()
