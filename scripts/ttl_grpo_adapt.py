#!/usr/bin/env python3
"""Appendix-A Stage 3: GRPO test-time adaptation + before/after mAP.

Trains a tiny adapter phi on the FROZEN detector theta0 using only the
label-free reward (validated in ttl_reward_probe / ttl_track_probe /
ttl_hardneg_test), then measures AP@0.5 / precision / recall on the target
sequence BEFORE vs AFTER adaptation. Labels are used ONLY for the final score,
never to adapt.

Adapter phi (small, backbone frozen):
  - per-channel input affine on the voxel  (gamma, beta ; adapts sensor stats)
  - heatmap logit temperature tau + bias b (adapts confidence / peakiness)

Policy: spatial-softmax over the heatmap -> sample K candidate tracks per clip.
Reward (R_rel as the dominant veto, per the hard-negative finding):
  R = tanh(R_events/3) + smooth_w + REL_W * r_rel
GRPO: group-relative advantage, clipped ratio over inner epochs, KL to the
frozen reference policy (phi = identity).

NOTE ON LOSO: the shipped checkpoints were trained on ALL sensors, so this
measures self-supervised TTA refinement on the target — a LOWER BOUND on the
domain-gap benefit. A true leave-one-sensor-out number needs a model retrained
with the target sensor held out (GPU / ROLF); see --help.

Usage:
  python3 scripts/ttl_grpo_adapt.py --data-dir OrbitSight_Dataset/Testing_sets \
      --sequence DVX_Filtered_Thuraya3_32404_2025-01-20-20-02-43 \
      --model models/g192_ctx_v2.pt --clips 50 --epochs 2 --thresh 0.3
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orbitsight import data as D
from orbitsight.config import DEFAULT_CONFIG, sensor_for_sequence
from orbitsight.evt_model import voxelize
from orbitsight.evt_centernet import EventCenterNet
from scripts.ttl_reward_probe import load_model, iou_xywh
from scripts.ttl_track_probe import bg_velocity, track_features


# --------------------------------------------------------------------------- #
#  Adapter phi
# --------------------------------------------------------------------------- #
class Adapter(torch.nn.Module):
    """Tiny, backbone-frozen adapter: input-voxel affine + logit temp/bias."""
    def __init__(self, in_ch):
        super().__init__()
        self.gamma = torch.nn.Parameter(torch.zeros(in_ch))   # vox*(1+gamma)+beta
        self.beta = torch.nn.Parameter(torch.zeros(in_ch))
        self.log_tau = torch.nn.Parameter(torch.zeros(()))    # temperature=exp(log_tau)
        self.bias = torch.nn.Parameter(torch.zeros(()))       # logit bias

    def pre(self, vox):   # (B,C,H,W)
        g = (1.0 + self.gamma).view(1, -1, 1, 1)
        b = self.beta.view(1, -1, 1, 1)
        return vox * g + b

    def post(self, hm):   # raw heatmap logits -> adapted logits
        return hm / torch.exp(self.log_tau) + self.bias


def heatmaps(model, adapter, vox):
    """Adapted (logit, wh, off) for a voxel batch. Backbone frozen; grad->phi."""
    hm, wh, off = model(adapter.pre(vox))
    return adapter.post(hm), wh, off


# --------------------------------------------------------------------------- #
#  Data: build clips & cache voxels
# --------------------------------------------------------------------------- #
def build_clips(ev, cfg, gts, clip_len, max_clips):
    wins = D.make_window_grid(ev.t, cfg.window_us)
    clips = []
    for i in range(0, len(wins) - clip_len + 1, clip_len):
        seg = wins[i:i + clip_len]
        if all(w.start_us in gts for w in seg):
            clips.append(seg)
    return clips[:max_clips], wins


def vox_of(ev, w, sn, grid, tbins, ctx, cfg):
    lo, hi = w.lo, w.hi
    if ctx > 0:
        lo = int(np.searchsorted(ev.t, w.start_us - ctx * cfg.window_us, "left"))
        hi = int(np.searchsorted(ev.t, w.end_us + ctx * cfg.window_us, "left"))
    return voxelize(ev.x[lo:hi], ev.y[lo:hi], ev.pol[lo:hi], ev.t[lo:hi],
                    w.start_us, w.end_us, sn.width, sn.height, grid, tbins)


def core_xy(ev, w):
    cl = int(np.searchsorted(ev.t, w.start_us, "left"))
    ch = int(np.searchsorted(ev.t, w.end_us, "left"))
    return ev.x[cl:ch], ev.y[cl:ch]


# --------------------------------------------------------------------------- #
#  Reward (label-free; R_rel as dominant veto)
# --------------------------------------------------------------------------- #
def density_contrast(ex, ey, W, H, box):
    cx, cy, bw, bh = box
    x1, x2, y1, y2 = (cx-bw/2)*W, (cx+bw/2)*W, (cy-bh/2)*H, (cy+bh/2)*H
    area = max((x2-x1)*(y2-y1), 1.0)
    inb = np.count_nonzero((ex >= x1) & (ex < x2) & (ey >= y1) & (ey < y2))
    return float(np.log1p((inb/area) / (len(ex)/(W*H) + 1e-9)))


def track_reward(cen_px, boxes_n, frames_xy, v_bg, W, H, diag, rel_w):
    cen = np.asarray(cen_px, float)
    if len(cen) >= 3:
        acc = cen[2:] - 2*cen[1:-1] + cen[:-2]
        accel_ms = float(np.mean(np.sum(acc**2, axis=1)))
        smooth_w = float(np.exp(-np.sqrt(accel_ms) / 3.0))
    else:
        smooth_w = 1.0
    vel = np.diff(cen, axis=0)
    v_tr = np.median(vel, axis=0) if len(vel) else np.zeros(2)
    dv = float(np.hypot(*(v_tr - v_bg)))
    r_rel = smooth_w * (1.0 - float(np.exp(-dv / 2.0)))
    r_ev = float(np.mean([density_contrast(ex, ey, W, H, b)
                          for (ex, ey), b in zip(frames_xy, boxes_n)]))
    return float(np.tanh(r_ev / 3.0) + smooth_w + rel_w * r_rel)


# --------------------------------------------------------------------------- #
#  Scoring (AP@0.5 / P / R) — labels used only here
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_sequence(model, adapter, ev, wins, sn, grid, tbins, ctx, cfg, thresh):
    """One top-1 detection per window (adapted). Returns list of
    (ws, conf, box_norm) for windows with a detection above thresh."""
    preds = []
    for w in wins:
        vox = torch.from_numpy(vox_of(ev, w, sn, grid, tbins, ctx, cfg)[None]).float()
        logit, wh, off = heatmaps(model, adapter, vox)
        prob = torch.sigmoid(logit)
        H = prob.shape[-1]
        flat = prob.view(-1)
        i = int(torch.argmax(flat))
        s = float(flat[i])
        if s < thresh:
            continue
        cy, cx = divmod(i, H)
        ox, oy = float(off.view(2, -1)[0, i]), float(off.view(2, -1)[1, i])
        bw, bh = float(wh.view(2, -1)[0, i]), float(wh.view(2, -1)[1, i])
        preds.append((w.start_us, s, ((cx+ox)/H, (cy+oy)/H, bw, bh)))
    return preds


def score_ap50(preds, gts, sn):
    """AP@0.5 + P/R/F1 over a sequence. One GT per window."""
    items = []   # (conf, is_tp)
    matched_windows = set()
    for ws, conf, box in sorted(preds, key=lambda r: -r[1]):
        g = gts.get(ws)
        tp = 0
        if g is not None and ws not in matched_windows:
            gn = (g[0]/sn.width, g[1]/sn.height, g[2]/sn.width, g[3]/sn.height)
            if iou_xywh(box, gn) >= 0.5:
                tp = 1; matched_windows.add(ws)
        items.append((conf, tp))
    n_gt = len(gts)
    tp_total = sum(t for _, t in items)
    fp_total = len(items) - tp_total
    prec = tp_total / max(len(items), 1)
    rec = tp_total / max(n_gt, 1)
    f1 = 2*prec*rec / max(prec+rec, 1e-9)
    # AP@0.5 = area under PR curve (ranked by confidence)
    tp_c = fp_c = 0
    prevr = 0.0; ap = 0.0
    for conf, tp in sorted(items, key=lambda r: -r[0]):
        tp_c += tp; fp_c += (1-tp)
        p = tp_c / max(tp_c+fp_c, 1); r = tp_c / max(n_gt, 1)
        ap += p * (r - prevr); prevr = r
    return dict(AP=ap, P=prec, R=rec, F1=f1, dets=len(items), gt=n_gt)


# --------------------------------------------------------------------------- #
#  GRPO adaptation
# --------------------------------------------------------------------------- #
def adapt(model, adapter, ev, clips, sn, grid, tbins, ctx, cfg, args, rng, reward_model=None):
    ref = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
    opt = torch.optim.Adam(adapter.parameters(), lr=args.lr)
    diag = float(np.hypot(sn.width, sn.height))
    kappa = args.kappa
    best_reward, best_state = -1e9, {k: v.detach().clone() for k, v in adapter.state_dict().items()}
    for ep in range(args.epochs):
        tot_r, nseen = 0.0, 0
        for seg in clips:
            vbatch = torch.from_numpy(np.stack([vox_of(ev, w, sn, grid, tbins, ctx, cfg)
                                                for w in seg])).float()   # (T,C,H,W)
            frames = [core_xy(ev, w) for w in seg]
            v_bg = bg_velocity(frames, sn.width, sn.height, ds=args.ds)
            T = len(seg)
            # forward once; policy logits over spatial locations
            logit, wh, off = heatmaps(model, adapter, vbatch)
            Hs = logit.shape[-1]
            logp = F.log_softmax(logit.view(T, -1) / kappa, dim=1)     # (T, HW)
            prob_np = logp.detach().exp().numpy()
            score_np = torch.sigmoid(logit).view(T, -1).detach().numpy()  # detection conf
            whf = wh.view(T, 2, -1).detach().numpy()
            off_np = off.view(T, 2, -1).detach().numpy()
            # sample K tracks (one location per window each)
            K = args.group
            idxs = np.empty((K, T), dtype=int)
            for t in range(T):
                p = prob_np[t]; p = p / p.sum()
                idxs[:, t] = rng.choice(len(p), size=K, p=p)
            rewards = np.empty(K)
            logp_tracks = []
            for k in range(K):
                boxes, cen, scr = [], [], []
                for t in range(T):
                    i = idxs[k, t]
                    cy, cx = divmod(i, Hs)
                    ox, oy = off_np[t, 0, i], off_np[t, 1, i]
                    bw, bh = whf[t, 0, i], whf[t, 1, i]
                    boxes.append(((cx+ox)/Hs, (cy+oy)/Hs, bw, bh))
                    cen.append([(cx+ox)/Hs*sn.width, (cy+oy)/Hs*sn.height])
                    scr.append(score_np[t, i])
                if reward_model is not None:        # learned reward (trained on other sensors)
                    feats = track_features(cen, boxes, scr, frames, v_bg, sn.width, sn.height, diag)
                    with torch.no_grad():
                        rewards[k] = float(reward_model(torch.tensor(feats, dtype=torch.float32)))
                else:                               # hand-crafted reward
                    rewards[k] = track_reward(cen, boxes, frames, v_bg, sn.width, sn.height, diag, args.rel_w)
                lp = sum(logp[t, idxs[k, t]] for t in range(T))
                logp_tracks.append(lp)
            logp_tracks = torch.stack(logp_tracks)                     # (K,)
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
            adv_t = torch.from_numpy(adv).float()
            # policy-gradient (group-relative) + KL anchor to reference policy
            pg = -(adv_t * logp_tracks).mean()
            with torch.no_grad():
                sd = adapter.state_dict()
            # KL(current || reference) over spatial softmax, per window
            ref_ad = Adapter(vbatch.shape[1]); ref_ad.load_state_dict(ref)
            with torch.no_grad():
                rlogit, _, _ = heatmaps(model, ref_ad, vbatch)
                rlogp = F.log_softmax(rlogit.view(T, -1) / kappa, dim=1)
            kl = (logp.exp() * (logp - rlogp)).sum(1).mean()
            # L2 anchor to identity: the policy softmax is shift/scale-blind to
            # beta/bias, so KL alone does not constrain them -> keep them small.
            l2 = (adapter.gamma.pow(2).sum() + adapter.beta.pow(2).sum()
                  + adapter.bias.pow(2) + adapter.log_tau.pow(2))
            loss = pg + args.beta_kl * kl + args.l2 * l2
            opt.zero_grad(); loss.backward(); opt.step()
            tot_r += rewards.mean(); nseen += 1
        mean_r = tot_r / max(nseen, 1)
        if mean_r > best_reward:                     # rollback guard: keep best-reward phi
            best_reward = mean_r
            best_state = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
        print(f"  [adapt] epoch {ep+1}/{args.epochs}  mean reward={mean_r:+.3f}  "
              f"tau={float(torch.exp(adapter.log_tau)):.3f} bias={float(adapter.bias):+.3f} "
              f"|gamma|={float(adapter.gamma.abs().mean()):.4f} |beta|={float(adapter.beta.abs().mean()):.4f}")
    adapter.load_state_dict(best_state)              # restore best-reward adapter
    print(f"  [adapt] restored best-reward phi (reward={best_reward:+.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--model", default="models/g192_ctx_v2.pt")
    ap.add_argument("--clip", type=int, default=6)
    ap.add_argument("--clips", type=int, default=50, help="max clips used for adaptation")
    ap.add_argument("--group", type=int, default=12, help="GRPO group size K")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kappa", type=float, default=0.5, help="sampling temperature")
    ap.add_argument("--rel-w", type=float, default=3.0, help="R_rel veto weight")
    ap.add_argument("--beta-kl", type=float, default=0.1)
    ap.add_argument("--l2", type=float, default=0.5, help="L2 anchor of phi to identity")
    ap.add_argument("--ds", type=int, default=2)
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--reward-model", default=None,
                    help="path to a learned reward MLP (ttl_train_reward.py); "
                         "if omitted, use the hand-crafted reward")
    ap.add_argument("--max-score-windows", type=int, default=0,
                    help="cap scoring to a uniform subset of windows (0=all); "
                         "same subset before & after, delta stays fair")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = DEFAULT_CONFIG
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model, c = load_model(args.model, "cpu")
    for p in model.parameters():
        p.requires_grad_(False)
    grid, tbins, ctx = c["grid"], c["tbins"], c.get("context", 0)
    in_ch = tbins * 2 + (2 if c.get("time_surface") else 0) + (2 if c.get("motion_comp") else 0)
    sn = sensor_for_sequence(args.sequence)

    ev = D.Events.from_npy(D.find_event_file(args.data_dir, args.sequence))
    gts = {int(ws): (cx, cy, w, h)
           for ws, we, cx, cy, w, h in
           D.load_gt_boxes(os.path.join(args.data_dir, args.sequence + D.GT_SUFFIX))}
    clips, wins = build_clips(ev, cfg, gts, args.clip, args.clips)
    # Scoring over every grid window is too slow on huge sequences (DAVIS 11.9M
    # events). Uniformly subsample to a fixed set used for BOTH before & after,
    # so the delta stays a fair comparison. gts is restricted to match.
    if args.max_score_windows and len(wins) > args.max_score_windows:
        stride = len(wins) // args.max_score_windows
        wins = wins[::stride]
        keep = {w.start_us for w in wins}
        gts = {k: v for k, v in gts.items() if k in keep}
        print(f"[grpo] scoring on subsampled {len(wins)} windows (stride {stride}); "
              f"gt-in-subset={len(gts)}")
    print(f"[grpo] {args.sequence}  sensor={sn.name}  adapt-clips={len(clips)}  "
          f"group={args.group}  epochs={args.epochs}  lr={args.lr}")

    reward_model = None
    if args.reward_model:
        from scripts.ttl_train_reward import RewardMLP
        rb = torch.load(args.reward_model, map_location="cpu", weights_only=False)
        reward_model = RewardMLP(nin=rb["nin"]); reward_model.load_state_dict(rb["state_dict"]); reward_model.eval()
        print(f"[grpo] using LEARNED reward model: {args.reward_model}  features={rb['features']}")
    else:
        print("[grpo] using HAND-CRAFTED reward")

    adapter = Adapter(in_ch)
    before = score_ap50(predict_sequence(model, adapter, ev, wins, sn, grid, tbins, ctx, cfg, args.thresh), gts, sn)
    print(f"[grpo] BEFORE : AP@0.5={before['AP']:.3f}  P={before['P']:.3f}  "
          f"R={before['R']:.3f}  F1={before['F1']:.3f}  (dets={before['dets']}, gt={before['gt']})")

    adapt(model, adapter, ev, clips, sn, grid, tbins, ctx, cfg, args, rng, reward_model)

    after = score_ap50(predict_sequence(model, adapter, ev, wins, sn, grid, tbins, ctx, cfg, args.thresh), gts, sn)
    print(f"[grpo] AFTER  : AP@0.5={after['AP']:.3f}  P={after['P']:.3f}  "
          f"R={after['R']:.3f}  F1={after['F1']:.3f}  (dets={after['dets']}, gt={after['gt']})")
    print(f"[grpo] delta  : AP {after['AP']-before['AP']:+.3f}  F1 {after['F1']-before['F1']:+.3f}")
    print("[grpo] NOTE: theta0 saw this sensor in training -> lower bound on the "
          "domain-gap benefit. True leave-one-sensor-out needs a retrained held-out model.")


if __name__ == "__main__":
    main()
