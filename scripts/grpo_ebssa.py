#!/usr/bin/env python3
"""Label-free GRPO test-time adaptation on EBSSA, scored BEFORE->AFTER on the
centroid metric (EBSSA's native label type).

Reuses the exact GRPO loop from ttl_grpo_adapt.adapt() but:
  * fixes the sensor resolution from the per-recording manifest (EBSSA xMax/yMax),
    instead of ttl_grpo_adapt's name-token routing (which would mis-size EBSSA);
  * scores before/after with the centroid-distance AP (score_centroid), not the
    box-IoU path (EBSSA has no native boxes).

Reward is the hand-crafted label-free reward by default (safe, sensor-agnostic);
pass --reward-model for a learned reward. NOTE: GT is used only to (a) select the
object-present clips to adapt on (build_clips) and (b) score — the reward itself
sees no labels, matching the challenge-side TTA methodology.

Usage:
  python3 scripts/grpo_ebssa.py --conv-dir ebssa/converted --key SL8RB_1957_davis_td
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orbitsight import data as D
from orbitsight.config import DEFAULT_CONFIG, Sensor
from scripts.ttl_reward_probe import load_model
from scripts.ttl_grpo_adapt import (build_clips, predict_sequence, score_ap50,
                                     adapt, Adapter)
from scripts.eval_ebssa import load_centroids, score_centroid


def _fmt(tag, c, b):
    print(f"[grpo-ebssa] {tag}: centroid AP={c['AP']:.3f} P={c['P']:.3f} "
          f"R={c['R']:.3f} F1={c['F1']:.3f} (dets={c['dets']}, gt={c['gt']})  "
          f"|  box-IoU AP={b['AP']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="models/g192_ctx_v2.pt")
    ap.add_argument("--reward-model", default=None)
    ap.add_argument("--radius", type=float, default=10.0)
    ap.add_argument("--thresh", type=float, default=0.0)   # threshold-free (AP is rank-based)
    ap.add_argument("--clip", type=int, default=6)
    ap.add_argument("--clips", type=int, default=50)
    ap.add_argument("--group", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--rel-w", type=float, default=3.0)
    ap.add_argument("--beta-kl", type=float, default=0.1)
    ap.add_argument("--l2", type=float, default=0.5)
    ap.add_argument("--ds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = DEFAULT_CONFIG
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    model, c = load_model(args.model, "cpu")
    for p in model.parameters():
        p.requires_grad_(False)
    grid, tbins, ctx = c["grid"], c["tbins"], c.get("context", 0)
    in_ch = tbins*2 + (2 if c.get("time_surface") else 0) + (2 if c.get("motion_comp") else 0)

    man = json.load(open(os.path.join(args.conv_dir, "_resolution.json")))
    w, h = man[args.key]["res"]; sn = Sensor("EBSSA", int(w), int(h))
    ev = D.Events.from_npy(os.path.join(args.conv_dir, f"{args.key}_labeled_events.npy"))
    gts = {int(ws): (cx, cy, bw, bh) for ws, we, cx, cy, bw, bh in
           D.load_gt_boxes(os.path.join(args.conv_dir, f"{args.key}{D.GT_SUFFIX}"))}
    cen = load_centroids(os.path.join(args.conv_dir, f"{args.key}_centroids.txt"))
    clips, wins = build_clips(ev, cfg, gts, args.clip, args.clips)

    reward_model = None
    if args.reward_model:
        from scripts.ttl_train_reward import RewardMLP
        rb = torch.load(args.reward_model, map_location="cpu", weights_only=False)
        reward_model = RewardMLP(nin=rb["nin"]); reward_model.load_state_dict(rb["state_dict"]); reward_model.eval()

    print(f"[grpo-ebssa] {args.key}  res={w}x{h}  adapt-clips={len(clips)}  "
          f"group={args.group} epochs={args.epochs} lr={args.lr}  "
          f"reward={'learned' if reward_model else 'hand-crafted'}  radius={args.radius}px")
    if not clips:
        print("[grpo-ebssa] !! no object-present clips to adapt on; aborting."); return

    adapter = Adapter(in_ch)
    b4 = predict_sequence(model, adapter, ev, wins, sn, grid, tbins, ctx, cfg, args.thresh)
    c0, b0 = score_centroid(b4, cen, sn, args.radius), score_ap50(b4, gts, sn)
    _fmt("BEFORE", c0, b0)

    adapt(model, adapter, ev, clips, sn, grid, tbins, ctx, cfg, args, rng, reward_model)

    af = predict_sequence(model, adapter, ev, wins, sn, grid, tbins, ctx, cfg, args.thresh)
    c1, b1 = score_centroid(af, cen, sn, args.radius), score_ap50(af, gts, sn)
    _fmt("AFTER ", c1, b1)
    print(f"[grpo-ebssa] delta: centroid AP {c1['AP']-c0['AP']:+.3f}  "
          f"P {c1['P']-c0['P']:+.3f}  R {c1['R']-c0['R']:+.3f}  F1 {c1['F1']-c0['F1']:+.3f}")


if __name__ == "__main__":
    main()
