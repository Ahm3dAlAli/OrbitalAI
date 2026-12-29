#!/usr/bin/env python3
"""Appendix-A Stage 2 (step 1): do the TRACK-level label-free rewards rank
candidate tracks by IoU?

Stage 1 (ttl_reward_probe.py) showed the per-window event-density reward
correlates with IoU, strongly on bright objects but weakly on faint ones. The
GRPO design's real differentiators are the track-level terms:

  R_smooth : constant-velocity prior  (-mean ||c_{t+1}-2c_t+c_{t-1}||^2 / d^2)
  R_rel    : motion relative to the background stars
             (||v_track - v_bg|| / d), v_bg estimated label-free from the
             whole event field by phase correlation of consecutive frames.

This probe samples candidate TRACKS over short clips, scores each track with the
label-free reward and with its true mean IoU (labels used ONLY to score), and
reports whether the track-level terms add signal over the heatmap score — the
key question for the faint-object regime.

Usage:
  python3 scripts/ttl_track_probe.py --data-dir OrbitSight_Dataset/Testing_sets \
      --sequence DVX_Filtered_Thuraya3_32404_2025-01-20-20-02-43 \
      --model models/g192_ctx_v2.pt --topk 6 --clip 6 --ntracks 24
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
from scripts.ttl_reward_probe import load_model, iou_xywh, spearman, event_density_contrast


def frame_hist(ex, ey, W, H, ds=8):
    """Downsampled 2D event-count image (for background-motion phase corr)."""
    gw, gh = max(W // ds, 1), max(H // ds, 1)
    if len(ex) == 0:
        return np.zeros((gh, gw), np.float32)
    hx = np.clip((ex / ds).astype(int), 0, gw - 1)
    hy = np.clip((ey / ds).astype(int), 0, gh - 1)
    img = np.zeros((gh, gw), np.float32)
    np.add.at(img, (hy, hx), 1.0)
    return img


def _parabolic(c, i):
    """Sub-pixel offset in [-0.5, 0.5] from a 1-D correlation slice about its
    integer peak index i (periodic), via 3-point parabolic interpolation."""
    n = len(c)
    a, b, d = c[(i - 1) % n], c[i], c[(i + 1) % n]
    denom = a - 2 * b + d
    return 0.0 if abs(denom) < 1e-9 else float(0.5 * (a - d) / denom)


def phase_shift_subpix(a, b):
    """Sub-pixel global (dx, dy) shift aligning a->b via phase correlation with
    parabolic peak refinement. Robust to the tiny object (a few events); the
    correlation peak is dominated by the background star field."""
    if a.sum() == 0 or b.sum() == 0:
        return 0.0, 0.0
    A = np.fft.rfft2(a); B = np.fft.rfft2(b)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-6
    r = np.fft.irfft2(R, s=a.shape)
    H, W = a.shape
    py, px = np.unravel_index(np.argmax(r), r.shape)
    sy = _parabolic(r[:, px], py)          # sub-pixel refine on each axis
    sx = _parabolic(r[py, :], px)
    dy = py + sy - (H if py > H // 2 else 0)
    dx = px + sx - (W if px > W // 2 else 0)
    return float(dx), float(dy)


def bg_velocity(frames_xy, W, H, ds=2):
    """Label-free background (star-field) velocity in px per 40 ms window.

    Stars drift sub-pixel per window, so a consecutive-frame shift is unmeasurable.
    We phase-correlate over MULTIPLE temporal baselines (1..T-1 windows) at fine
    resolution with sub-pixel refinement, divide each shift by its baseline, and
    take the median — larger baselines make the sub-pixel drift measurable."""
    imgs = [frame_hist(ex, ey, W, H, ds) for ex, ey in frames_xy]
    T = len(imgs)
    vels = []
    for d in range(1, T):                   # all baselines, longest = clearest
        for t in range(T - d):
            dx, dy = phase_shift_subpix(imgs[t], imgs[t + d])
            vels.append([dx * ds / d, dy * ds / d])   # -> px per window
    return np.median(np.array(vels), axis=0) if vels else np.zeros(2)


# --------------------------------------------------------------------------- #
#  Shared track feature extractor (used by the probe, the reward-model trainer,
#  and the GRPO loop).  All features are LABEL-FREE and available at test time.
#    [mean_score, mean_density_contrast, smooth_w, r_rel]
# --------------------------------------------------------------------------- #
def track_features(cen_px, boxes_n, scores, frames_xy, v_bg, W, H, diag):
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
    revs = []
    for (ex, ey), b in zip(frames_xy, boxes_n):
        cx, cy, bw, bh = b
        x1, x2, y1, y2 = (cx-bw/2)*W, (cx+bw/2)*W, (cy-bh/2)*H, (cy+bh/2)*H
        area = max((x2-x1)*(y2-y1), 1.0)
        inb = np.count_nonzero((ex >= x1) & (ex < x2) & (ey >= y1) & (ey < y2))
        revs.append(np.log1p((inb/area) / (len(ex)/(W*H) + 1e-9)))
    return np.array([float(np.mean(scores)), float(np.mean(revs)), smooth_w, r_rel], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--model", default="models/g192_ctx_v2.pt")
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--clip", type=int, default=6, help="windows per clip")
    ap.add_argument("--ntracks", type=int, default=24, help="sampled tracks/clip")
    ap.add_argument("--ds", type=int, default=2, help="bg-motion downsample (finer = sub-pixel reach)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-clips", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = DEFAULT_CONFIG
    dev = args.device
    model, c = load_model(args.model, dev)
    grid, tbins, ctx = c["grid"], c["tbins"], c.get("context", 0)
    sn = sensor_for_sequence(args.sequence)
    diag = float(np.hypot(sn.width, sn.height))
    rng = np.random.default_rng(args.seed)

    ev = D.Events.from_npy(D.find_event_file(args.data_dir, args.sequence))
    gts = {int(ws): (cx, cy, w, h)
           for ws, we, cx, cy, w, h in
           D.load_gt_boxes(os.path.join(args.data_dir, args.sequence + D.GT_SUFFIX))}
    wins = D.make_window_grid(ev.t, cfg.window_us)

    # clips = runs of `clip` consecutive grid windows all having GT
    clips = []
    for i in range(0, len(wins) - args.clip + 1, args.clip):
        seg = wins[i:i + args.clip]
        if all(w.start_us in gts for w in seg):
            clips.append(seg)
    clips = clips[:args.max_clips]
    print(f"[track-probe] {args.sequence}  sensor={sn.name}  clips={len(clips)} "
          f"(len {args.clip})  topk={args.topk}  ntracks={args.ntracks}")

    def run_window(w):
        ws, we, lo, hi = w.start_us, w.end_us, w.lo, w.hi
        if ctx > 0:
            lo = int(np.searchsorted(ev.t, ws - ctx * cfg.window_us, "left"))
            hi = int(np.searchsorted(ev.t, we + ctx * cfg.window_us, "left"))
        vox = voxelize(ev.x[lo:hi], ev.y[lo:hi], ev.pol[lo:hi], ev.t[lo:hi],
                       ws, we, sn.width, sn.height, grid, tbins)
        xin = torch.as_tensor(vox, dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            hm, wh, off = model(xin)
        peaks = decode_peaks(hm.cpu(), wh.cpu(), off.cpu(), topk=args.topk)[0]
        cl = int(np.searchsorted(ev.t, ws, "left")); ch = int(np.searchsorted(ev.t, we, "left"))
        return peaks, ev.x[cl:ch], ev.y[cl:ch]

    pooled = []   # (score, r_smooth, r_rel, r_events, reward_full, mean_iou)
    per_clip = []
    for seg in clips:
        W = [run_window(w) for w in seg]           # [(peaks, ex, ey)] per window
        peaks = [p for p, _, _ in W]
        # background (star-field) velocity, px/window, sub-pixel multi-baseline
        v_bg = bg_velocity([(w_ex, w_ey) for _, w_ex, w_ey in W],
                           sn.width, sn.height, ds=args.ds)
        gtn = [(gts[w.start_us][0]/sn.width, gts[w.start_us][1]/sn.height,
                gts[w.start_us][2]/sn.width, gts[w.start_us][3]/sn.height) for w in seg]

        # candidate tracks: maxscore + random peak-per-window
        cand_tracks = []
        cand_tracks.append([0] * len(seg))                       # argmax-score track
        for _ in range(args.ntracks - 1):
            cand_tracks.append([int(rng.integers(0, len(peaks[t]))) for t in range(len(seg))])

        clip_rows = []
        for idxs in cand_tracks:
            boxes = [(peaks[t][idxs[t]][1], peaks[t][idxs[t]][2],
                      peaks[t][idxs[t]][3], peaks[t][idxs[t]][4]) for t in range(len(seg))]
            scores = [peaks[t][idxs[t]][0] for t in range(len(seg))]
            cen = np.array([[b[0]*sn.width, b[1]*sn.height] for b in boxes])  # px
            # R_smooth (constant-velocity prior), and an RMS acceleration (px)
            # used to GATE R_rel so erratic tracks cannot earn relative-motion reward.
            if len(cen) >= 3:
                acc = cen[2:] - 2*cen[1:-1] + cen[:-2]
                accel_ms = float(np.mean(np.sum(acc**2, axis=1)))        # px^2
                r_smooth = -accel_ms / (diag**2)
                smooth_w = float(np.exp(-np.sqrt(accel_ms) / 3.0))       # ~1 smooth, ~0 erratic
            else:
                r_smooth, smooth_w = 0.0, 1.0
            # R_rel: smooth motion that DIFFERS from the background star field.
            # Scaled to realistic per-window px motion (V0~2 px/win) and gated by
            # smoothness: random tracks -> ~0, stars (v~=v_bg) -> ~0, object -> high.
            vel = np.diff(cen, axis=0)
            v_tr = np.median(vel, axis=0) if len(vel) else np.zeros(2)
            dv = float(np.hypot(*(v_tr - v_bg)))                         # px/window
            r_rel = smooth_w * (1.0 - float(np.exp(-dv / 2.0)))
            # R_events (mean density contrast over windows)
            r_ev = float(np.mean([event_density_contrast(W[t][1], W[t][2], sn.width, sn.height, boxes[t])
                                  for t in range(len(seg))]))
            miou = float(np.mean([iou_xywh(boxes[t], gtn[t]) for t in range(len(seg))]))
            clip_rows.append((float(np.mean(scores)), r_smooth, r_rel, r_ev, miou))
        per_clip.append(np.array(clip_rows))
        pooled.extend(clip_rows)

    arr = np.array(pooled)  # (N,5): score, smooth, rel, events, iou
    sc, sm, rl, evn, io = arr.T

    def z(a):
        return (a - a.mean()) / (a.std() + 1e-9)
    reward_track = z(sm) + z(rl) + z(evn)           # label-free track reward
    reward_all = z(sc) + z(sm) + z(rl) + z(evn)

    print(f"\n[track-probe] candidate tracks={len(arr)}  mean track-IoU={io.mean():.3f}")
    print("\n  Spearman corr with true mean track-IoU (label-free unless noted):")
    print(f"    heatmap score (mean) : {spearman(sc, io):+.3f}   (baseline, not label-free-only)")
    print(f"    R_smooth             : {spearman(sm, io):+.3f}")
    print(f"    R_rel (vs stars)     : {spearman(rl, io):+.3f}")
    print(f"    R_events             : {spearman(evn, io):+.3f}")
    print(f"    R_track (sm+rel+ev)  : {spearman(reward_track, io):+.3f}   <-- pure label-free")
    print(f"    R_all (+score)       : {spearman(reward_all, io):+.3f}")

    def pick(colsel):
        vals = []
        for M in per_clip:
            s = colsel(M)
            vals.append(M[int(np.argmax(s)), 4])
        return float(np.mean(vals))
    print("\n  Mean track-IoU of the track PICKED per clip:")
    print(f"    by score        : {pick(lambda M: M[:,0]):.3f}")
    print(f"    by R_track       : {pick(lambda M: z(M[:,1])+z(M[:,2])+z(M[:,3])):.3f}  (label-free)")
    print(f"    by R_all         : {pick(lambda M: z(M[:,0])+z(M[:,1])+z(M[:,2])+z(M[:,3])):.3f}")
    print(f"    random           : {pick(lambda M: np.arange(len(M))[::-1]*0+ np.random.default_rng(1).random(len(M))):.3f}")
    print(f"    oracle (best)    : {pick(lambda M: M[:,4]):.3f}")


if __name__ == "__main__":
    main()
