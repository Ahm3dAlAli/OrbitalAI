#!/usr/bin/env python3
"""Appendix-A Stage 2 (step 2): the hard-negative test for R_rel.

The reward's #1 failure mode (doc Section 4) is reward-gaming by a bright STAR:
it is smooth and high-contrast, so R_smooth and R_events happily accept it. The
ONLY term meant to reject it is R_rel — a star moves WITH the background field
(v ~= v_bg) while an orbiting object does not.

This test builds, per clip, synthetic hard negatives: smooth constant-velocity
"star" tracks seeded on real high-density event spots and moving at the
estimated background velocity v_bg. It compares each reward term on these star
tracks against the true object (GT) track, and reports:

  - whether R_smooth / R_events FAIL to separate star from object (they should)
  - whether R_rel SUCCEEDS (star reward < object reward)
  - per-clip separation accuracy of each signal

Labels (GT track) are used only as the "real object" exemplar and to seed stars
away from the object — never to adapt anything.

Usage:
  python3 scripts/ttl_hardneg_test.py --data-dir OrbitSight_Dataset/Testing_sets \
      --sequence 2025_12_23_20_53_46_EVK4_mag7.3 --clip 6 --nstars 8
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orbitsight import data as D
from orbitsight.config import DEFAULT_CONFIG, sensor_for_sequence
from scripts.ttl_track_probe import bg_velocity, frame_hist


def track_rewards(cen_px, boxes_n, frames_xy, v_bg, W, H, diag):
    """Compute (R_smooth, R_rel, R_events) for a track.
    cen_px: (T,2) centres in px; boxes_n: list of (cx,cy,w,h) normalized."""
    cen = np.asarray(cen_px, float)
    if len(cen) >= 3:
        acc = cen[2:] - 2*cen[1:-1] + cen[:-2]
        accel_ms = float(np.mean(np.sum(acc**2, axis=1)))
        r_smooth = -accel_ms / (diag**2)
        smooth_w = float(np.exp(-np.sqrt(accel_ms) / 3.0))
    else:
        r_smooth, smooth_w = 0.0, 1.0
    vel = np.diff(cen, axis=0)
    v_tr = np.median(vel, axis=0) if len(vel) else np.zeros(2)
    dv = float(np.hypot(*(v_tr - v_bg)))
    r_rel = smooth_w * (1.0 - float(np.exp(-dv / 2.0)))
    # event-density contrast averaged over windows
    revs = []
    for (ex, ey), b in zip(frames_xy, boxes_n):
        cx, cy, bw, bh = b
        x1, x2, y1, y2 = (cx-bw/2)*W, (cx+bw/2)*W, (cy-bh/2)*H, (cy+bh/2)*H
        area = max((x2-x1)*(y2-y1), 1.0)
        inb = np.count_nonzero((ex >= x1) & (ex < x2) & (ey >= y1) & (ey < y2))
        revs.append(np.log1p((inb/area) / (len(ex)/(W*H) + 1e-9)))
    return r_smooth, r_rel, float(np.mean(revs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--clip", type=int, default=6)
    ap.add_argument("--nstars", type=int, default=8)
    ap.add_argument("--ds", type=int, default=2)
    ap.add_argument("--max-clips", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = DEFAULT_CONFIG
    sn = sensor_for_sequence(args.sequence)
    diag = float(np.hypot(sn.width, sn.height))
    rng = np.random.default_rng(args.seed)

    ev = D.Events.from_npy(D.find_event_file(args.data_dir, args.sequence))
    gts = {int(ws): (cx, cy, w, h)
           for ws, we, cx, cy, w, h in
           D.load_gt_boxes(os.path.join(args.data_dir, args.sequence + D.GT_SUFFIX))}
    wins = D.make_window_grid(ev.t, cfg.window_us)
    clips = []
    for i in range(0, len(wins) - args.clip + 1, args.clip):
        seg = wins[i:i + args.clip]
        if all(w.start_us in gts for w in seg):
            clips.append(seg)
    clips = clips[:args.max_clips]
    print(f"[hardneg] {args.sequence}  sensor={sn.name}  clips={len(clips)}  nstars/clip={args.nstars}")

    agg = {"obj": {"sm": [], "rel": [], "ev": []},
           "star": {"sm": [], "rel": [], "ev": []}}
    sep_rel = sep_sm = sep_ev = sep_track = 0
    nclip = 0

    for seg in clips:
        frames = []
        for w in seg:
            cl = int(np.searchsorted(ev.t, w.start_us, "left"))
            ch = int(np.searchsorted(ev.t, w.end_us, "left"))
            frames.append((ev.x[cl:ch], ev.y[cl:ch]))
        v_bg = bg_velocity(frames, sn.width, sn.height, ds=args.ds)

        # real object track (GT)
        gcen = np.array([[gts[w.start_us][0], gts[w.start_us][1]] for w in seg], float)
        gbox = [(gts[w.start_us][0]/sn.width, gts[w.start_us][1]/sn.height,
                 gts[w.start_us][2]/sn.width, gts[w.start_us][3]/sn.height) for w in seg]
        typ_w = float(np.median([b[2] for b in gbox])); typ_h = float(np.median([b[3] for b in gbox]))
        r_obj = track_rewards(gcen, gbox, frames, v_bg, sn.width, sn.height, diag)

        # hard-negative star tracks: seed on real high-density spots (away from
        # the object), move at constant v_bg (a real star's apparent motion).
        img = frame_hist(frames[0][0], frames[0][1], sn.width, sn.height, ds=args.ds)
        gx0, gy0 = gcen[0]
        flat = img.flatten()
        order = np.argsort(flat)[::-1]
        seeds = []
        for idx in order[:200]:
            gy, gx = divmod(int(idx), img.shape[1])
            px, py = (gx + 0.5) * args.ds, (gy + 0.5) * args.ds
            if np.hypot(px - gx0, py - gy0) > 3 * max(typ_w*sn.width, 8):  # not the object
                seeds.append((px, py))
            if len(seeds) >= args.nstars:
                break
        if not seeds:
            continue
        star_rewards = []
        for (px, py) in seeds:
            cen = np.array([[px + t*v_bg[0], py + t*v_bg[1]] for t in range(len(seg))])
            boxes = [(c[0]/sn.width, c[1]/sn.height, typ_w, typ_h) for c in cen]
            star_rewards.append(track_rewards(cen, boxes, frames, v_bg, sn.width, sn.height, diag))
        star_rewards = np.array(star_rewards)  # (nstars, 3): sm, rel, ev

        agg["obj"]["sm"].append(r_obj[0]); agg["obj"]["rel"].append(r_obj[1]); agg["obj"]["ev"].append(r_obj[2])
        agg["star"]["sm"].append(star_rewards[:, 0].mean())
        agg["star"]["rel"].append(star_rewards[:, 1].mean())
        agg["star"]["ev"].append(star_rewards[:, 2].mean())
        # separation: does the object beat ALL star hard-negatives on each signal?
        sep_sm += int(r_obj[0] > star_rewards[:, 0].max())
        sep_rel += int(r_obj[1] > star_rewards[:, 1].max())
        sep_ev += int(r_obj[2] > star_rewards[:, 2].max())
        obj_tr = r_obj[0] + r_obj[1] + r_obj[2]
        star_tr = (star_rewards.sum(axis=1)).max()
        sep_track += int(obj_tr > star_tr)
        nclip += 1

    def m(k, t):
        return float(np.mean(agg[k][t])) if agg[k][t] else float("nan")
    print(f"\n  Mean reward: OBJECT vs STAR hard-negative  (over {nclip} clips)")
    print(f"    R_smooth : object {m('obj','sm'):+.4f}   star {m('star','sm'):+.4f}   "
          f"-> {'separates' if m('obj','sm')>m('star','sm') else 'FAILS (star>=obj)'}")
    print(f"    R_events : object {m('obj','ev'):+.4f}   star {m('star','ev'):+.4f}   "
          f"-> {'separates' if m('obj','ev')>m('star','ev') else 'FAILS (star>=obj)'}")
    print(f"    R_rel    : object {m('obj','rel'):+.4f}   star {m('star','rel'):+.4f}   "
          f"-> {'separates' if m('obj','rel')>m('star','rel') else 'FAILS (star>=obj)'}")
    print(f"\n  Per-clip accuracy (object beats ALL {args.nstars} star negatives):")
    print(f"    by R_smooth : {sep_sm/max(nclip,1):.2f}")
    print(f"    by R_events : {sep_ev/max(nclip,1):.2f}")
    print(f"    by R_rel    : {sep_rel/max(nclip,1):.2f}   <-- the anti-star term")
    print(f"    by R_track  : {sep_track/max(nclip,1):.2f}   (sm+rel+ev combined)")


if __name__ == "__main__":
    main()
