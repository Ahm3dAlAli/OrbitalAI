#!/usr/bin/env python3
"""Learned reward model for GRPO test-time adaptation.

Trains a tiny MLP  q(features) -> predicted track IoU  on LABELLED Phase 1 data,
using only LABEL-FREE track features [mean_score, mean_density, smooth_w, r_rel].
Labels (true IoU) are the training target; at test time the model runs label-free
and replaces the hand-crafted GRPO reward — letting the data choose the term
weights (e.g. how hard to veto star-like motion) instead of hand tuning.

Leave-one-sensor-out: pass --train-sequences from sensors OTHER than the target
so labels never touch the target domain.

Usage:
  python3 scripts/ttl_train_reward.py --data-dir OrbitSight_Dataset/Testing_sets \
      --train-sequences 2025_12_23_20_53_46_EVK4_mag7.3 \
                        DAVIS_SAOCOM1B_46265_2024-12-04-18-21-37 \
      --model models/g192_ctx_v2.pt --out models/reward_mlp.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orbitsight import data as D
from orbitsight.config import DEFAULT_CONFIG, sensor_for_sequence
from orbitsight.evt_model import voxelize
from orbitsight.evt_centernet import decode_peaks
from scripts.ttl_reward_probe import load_model, iou_xywh
from scripts.ttl_track_probe import bg_velocity, track_features


class RewardMLP(nn.Module):
    """q(features)->IoU in [0,1]. Stores input normalization in the checkpoint."""
    def __init__(self, nin=4, hid=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nin, hid), nn.GELU(),
                                 nn.Linear(hid, hid), nn.GELU(),
                                 nn.Linear(hid, 1))
        self.register_buffer("mu", torch.zeros(nin))
        self.register_buffer("sd", torch.ones(nin))

    def forward(self, x):
        return torch.sigmoid(self.net((x - self.mu) / self.sd)).squeeze(-1)


def gather(ev, gts, model, c, sn, cfg, topk, clip, ntracks, max_clips, seed):
    grid, tbins, ctx = c["grid"], c["tbins"], c.get("context", 0)
    diag = float(np.hypot(sn.width, sn.height))
    rng = np.random.default_rng(seed)
    wins = D.make_window_grid(ev.t, cfg.window_us)
    clips = []
    for i in range(0, len(wins) - clip + 1, clip):
        seg = wins[i:i + clip]
        if all(w.start_us in gts for w in seg):
            clips.append(seg)
    clips = clips[:max_clips]
    feats, ious = [], []
    for seg in clips:
        W = []
        for w in seg:
            lo, hi = w.lo, w.hi
            if ctx > 0:
                lo = int(np.searchsorted(ev.t, w.start_us - ctx*cfg.window_us, "left"))
                hi = int(np.searchsorted(ev.t, w.end_us + ctx*cfg.window_us, "left"))
            vox = voxelize(ev.x[lo:hi], ev.y[lo:hi], ev.pol[lo:hi], ev.t[lo:hi],
                           w.start_us, w.end_us, sn.width, sn.height, grid, tbins)
            with torch.no_grad():
                hm, wh, off = model(torch.as_tensor(vox, dtype=torch.float32).unsqueeze(0))
            peaks = decode_peaks(hm, wh, off, topk=topk)[0]
            cl = int(np.searchsorted(ev.t, w.start_us, "left")); ch = int(np.searchsorted(ev.t, w.end_us, "left"))
            W.append((peaks, ev.x[cl:ch], ev.y[cl:ch]))
        peaks = [p for p, _, _ in W]
        v_bg = bg_velocity([(x, y) for _, x, y in W], sn.width, sn.height, ds=2)
        gtn = [(gts[w.start_us][0]/sn.width, gts[w.start_us][1]/sn.height,
                gts[w.start_us][2]/sn.width, gts[w.start_us][3]/sn.height) for w in seg]
        tracks = [[0]*len(seg)] + [[int(rng.integers(0, len(peaks[t]))) for t in range(len(seg))]
                                   for _ in range(ntracks - 1)]
        for idxs in tracks:
            boxes = [(peaks[t][idxs[t]][1], peaks[t][idxs[t]][2], peaks[t][idxs[t]][3], peaks[t][idxs[t]][4])
                     for t in range(len(seg))]
            scores = [peaks[t][idxs[t]][0] for t in range(len(seg))]
            cen = [[b[0]*sn.width, b[1]*sn.height] for b in boxes]
            feats.append(track_features(cen, boxes, scores, [(x, y) for _, x, y in W],
                                        v_bg, sn.width, sn.height, diag))
            ious.append(float(np.mean([iou_xywh(boxes[t], gtn[t]) for t in range(len(seg))])))
    return np.array(feats), np.array(ious)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-sequences", nargs="+", required=True)
    ap.add_argument("--model", default="models/g192_ctx_v2.pt")
    ap.add_argument("--out", default="models/reward_mlp.pt")
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--clip", type=int, default=6)
    ap.add_argument("--ntracks", type=int, default=24)
    ap.add_argument("--max-clips", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = DEFAULT_CONFIG
    model, c = load_model(args.model, "cpu")
    X, y = [], []
    for seq in args.train_sequences:
        sn = sensor_for_sequence(seq)
        ev = D.Events.from_npy(D.find_event_file(args.data_dir, seq))
        gts = {int(ws): (cx, cy, w, h) for ws, we, cx, cy, w, h in
               D.load_gt_boxes(os.path.join(args.data_dir, seq + D.GT_SUFFIX))}
        f, i = gather(ev, gts, model, c, sn, cfg, args.topk, args.clip,
                      args.ntracks, args.max_clips, args.seed)
        print(f"  gathered {len(f)} tracks from {seq} ({sn.name})")
        X.append(f); y.append(i)
    X = np.concatenate(X); y = np.concatenate(y)
    print(f"[reward] total tracks={len(X)}  mean IoU={y.mean():.3f}  feat dim={X.shape[1]}")

    Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    net = RewardMLP(nin=X.shape[1])
    net.mu.copy_(Xt.mean(0)); net.sd.copy_(Xt.std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    lossf = nn.MSELoss()
    for ep in range(args.epochs):
        opt.zero_grad(); pred = net(Xt); loss = lossf(pred, yt); loss.backward(); opt.step()
    # report correlation of learned reward with true IoU (train fit)
    with torch.no_grad():
        pr = net(Xt).numpy()
    rx, ry = np.argsort(np.argsort(pr)), np.argsort(np.argsort(y))
    print(f"[reward] train MSE={float(loss):.4f}  Spearman(pred,IoU)={np.corrcoef(rx,ry)[0,1]:+.3f}")
    # learned feature weights (sign/scale of first layer, informal)
    w0 = net.net[0].weight.detach().abs().mean(0).numpy()
    print(f"[reward] mean |w| per feature [score,density,smooth,rel] = {np.round(w0,3)}")
    torch.save({"state_dict": net.state_dict(), "nin": X.shape[1],
                "features": ["mean_score", "mean_density", "smooth_w", "r_rel"]}, args.out)
    print(f"[reward] saved -> {args.out}")


if __name__ == "__main__":
    main()
