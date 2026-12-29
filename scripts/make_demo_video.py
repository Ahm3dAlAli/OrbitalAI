#!/usr/bin/env python3
"""Pitch demo video: raw event stream -> detector box locking on, live CPU latency.

Renders one frame per 40 ms window at the sensor's native resolution (red =
positive polarity, blue = negative), runs the real detector per window, times
the per-window inference on CPU, and overlays the predicted box + a running
"XX ms . CPU" latency counter.

Structure: a few seconds of raw events with "Can you spot the satellite?" (no
box) -> reveal, box tracks the object for the rest. Encoded with OpenCV (mp4v).

  python3 scripts/make_demo_video.py --sequence DAVIS_SAOCOM1B_46265_2024-12-04-18-21-37 \
      --start 3243 --nwin 325 --teaser 75 --scale 3 --out figures_ttl/orbitsight_demo.mp4
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orbitsight import data as D
from orbitsight.config import DEFAULT_CONFIG, sensor_for_sequence
from orbitsight.evt_model import voxelize
from scripts.ttl_reward_probe import load_model
from orbitsight.evt_centernet import decode


def render_events(ex, ey, W, H, bg=18):
    """Native-res BGR frame: + polarity red, - polarity blue on dark bg."""
    img = np.full((H, W, 3), bg, np.uint8)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="OrbitSight_Dataset/Testing_sets")
    ap.add_argument("--sequence", default="DAVIS_SAOCOM1B_46265_2024-12-04-18-21-37")
    ap.add_argument("--model", default="models/g192_ctx_v2.pt")
    ap.add_argument("--start", type=int, default=3243, help="start window index")
    ap.add_argument("--nwin", type=int, default=325, help="windows (frames)")
    ap.add_argument("--teaser", type=int, default=75, help="frames with no box (the quiz)")
    ap.add_argument("--scale", type=int, default=3, help="upscale factor")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--thresh", type=float, default=0.25)
    ap.add_argument("--out", default="figures_ttl/orbitsight_demo.mp4")
    args = ap.parse_args()

    cfg = DEFAULT_CONFIG
    model, c = load_model(args.model, "cpu")
    grid, tbins, ctx = c["grid"], c["tbins"], c.get("context", 0)
    sn = sensor_for_sequence(args.sequence)
    W, H, S = sn.width, sn.height, args.scale
    ev = D.Events.from_npy(D.find_event_file(args.data_dir, args.sequence))
    wins = D.make_window_grid(ev.t, cfg.window_us)
    seg = wins[args.start:] if args.nwin <= 0 else wins[args.start:args.start + args.nwin]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                         args.fps, (W * S, H * S))
    lat_hist = []
    last_box = None
    GREEN = (0, 255, 0); RED = (0, 0, 255); BLUE = (255, 0, 0); WHITE = (255, 255, 255)
    for fi, w in enumerate(seg):
        # --- raw event frame (native res) ---
        cl = int(np.searchsorted(ev.t, w.start_us, "left"))
        ch = int(np.searchsorted(ev.t, w.end_us, "left"))
        ex = np.clip(ev.x[cl:ch].astype(int), 0, W - 1)
        ey = np.clip(ev.y[cl:ch].astype(int), 0, H - 1)
        pol = ev.pol[cl:ch]
        img = np.full((H, W, 3), 18, np.uint8)
        img[ey[pol <= 0], ex[pol <= 0]] = BLUE
        img[ey[pol > 0], ex[pol > 0]] = RED

        # --- detector + per-window latency (CPU) ---
        t0 = time.perf_counter()
        lo, hi = w.lo, w.hi
        if ctx > 0:
            lo = int(np.searchsorted(ev.t, w.start_us - ctx * cfg.window_us, "left"))
            hi = int(np.searchsorted(ev.t, w.end_us + ctx * cfg.window_us, "left"))
        vox = voxelize(ev.x[lo:hi], ev.y[lo:hi], ev.pol[lo:hi], ev.t[lo:hi],
                       w.start_us, w.end_us, W, H, grid, tbins)
        with torch.no_grad():
            hm, wh, off = model(torch.as_tensor(vox, dtype=torch.float32).unsqueeze(0))
        dec = decode(hm, wh, off, topk=1)[0]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        lat_hist.append(lat_ms)
        box = None
        if dec and dec[0][0] >= args.thresh:
            s, cx, cy, bw, bh = dec[0]
            box = (cx * W, cy * H, bw * W, bh * H, s)
            last_box = box

        # --- upscale + overlays ---
        big = cv2.resize(img, (W * S, H * S), interpolation=cv2.INTER_NEAREST)
        reveal = fi >= args.teaser
        drawb = box if box is not None else (last_box if reveal else None)
        if reveal and drawb is not None:
            cx, cy, bw, bh, s = drawb
            bw = max(bw, 14); bh = max(bh, 14)                  # min visible size
            x1, y1 = int((cx - bw/2) * S), int((cy - bh/2) * S)
            x2, y2 = int((cx + bw/2) * S), int((cy + bh/2) * S)
            cv2.rectangle(big, (x1, y1), (x2, y2), GREEN, 2)
            # cross-hair + label
            cv2.putText(big, f"RSO  {s:.2f}", (x1, max(y1 - 8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2, cv2.LINE_AA)

        # latency counter (rolling median, stable) — proves real-time
        med = float(np.median(lat_hist[-15:]))
        cv2.putText(big, f"{med:4.0f} ms  |  CPU", (14, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2, cv2.LINE_AA)
        cv2.putText(big, f"{sn.name}  {W}x{H}  40ms window", (14, H*S - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        if not reveal:
            txt = "Can you spot the satellite?"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.putText(big, txt, ((W*S - tw)//2, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)

        vw.write(big)
    vw.release()
    print(f"[demo] wrote {args.out}  frames={len(seg)}  {len(seg)/args.fps:.1f}s @ {args.fps}fps")
    print(f"[demo] per-window inference: median={np.median(lat_hist):.1f} ms  "
          f"p90={np.percentile(lat_hist,90):.1f} ms  (CPU, incl. voxelize+forward+decode)")


if __name__ == "__main__":
    main()
