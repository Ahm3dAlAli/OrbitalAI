#!/usr/bin/env python3
"""Train the CenterNet-style event transformer (fair localization head).

GPU-ready with a leakage-safe validation split + early stopping, so you can set
a high epoch cap and let it stop itself (recommended on rolf: --epochs 40
--patience 6 --augment --device cuda).

Examples
--------
CPU (laptop):
    python3 scripts/train_centernet.py --grid 128 --augment --epochs 22

rolf (GPU):
    python3 scripts/train_centernet.py --device cuda --grid 192 --augment \
        --epochs 40 --patience 6 --batch 128 --workers 8 --out models/evt_g192.pt
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orbitsight.config import DEFAULT_CONFIG, TRAIN_SEQUENCES, sensor_for_sequence
from orbitsight.augment import AugCfg
from orbitsight.inject import CropLibrary, InjectCfg
from orbitsight.evt_centernet import EventCenterNet, build_targets, centernet_loss
from scripts.train_transformer import WindowSet


def _split_items(items, val_frac, seed):
    """Stratified train/val split on windows (keep pos/neg ratio in both)."""
    rng = np.random.default_rng(seed)
    pos = [it for it in items if it[5] is not None]
    neg = [it for it in items if it[5] is None]
    rng.shuffle(pos); rng.shuffle(neg)
    npv, nnv = int(len(pos) * val_frac), int(len(neg) * val_frac)
    val = pos[:npv] + neg[:nnv]
    train = pos[npv:] + neg[nnv:]
    rng.shuffle(train); rng.shuffle(val)
    return train, val


def _run_epoch(model, dl, hm_size, device, opt=None, hard_neg=0.0, iou_size=False,
               iou_margin=0.15, iou_lambda=2.0, min_radius=1):
    train = opt is not None
    model.train(train)
    tot = lh = 0.0; nb = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for vox, has, gt in dl:
            boxes = [(float(has[i]), *gt[i].tolist()) for i in range(len(has))]
            tgt = [t.to(device) for t in build_targets(boxes, hm_size, min_radius=min_radius)]
            vox = vox.to(device, non_blocking=True)
            if train:
                opt.zero_grad()
            hm, wh, off = model(vox)
            # hard-negative mining only during training (clean val loss)
            loss, l_hm = centernet_loss(hm, wh, off, tgt,
                                        hard_neg_w=hard_neg if train else 0.0,
                                        iou_size=iou_size, iou_margin=iou_margin,
                                        iou_lambda=iou_lambda)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tot += loss.item(); lh += l_hm; nb += 1
    return tot / max(nb, 1), lh / max(nb, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="OrbitSight_Dataset/Training_sets")
    ap.add_argument("--out", default="models/evt_centernet.pt")
    ap.add_argument("--variant", choices=["evt", "lina", "ssm"], default="evt",
                    help="encoder token mixer: evt=masked attention, lina=linear "
                         "attention, ssm=diagonal state-space (S4D-style)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6,
                    help="early-stop after this many epochs w/o val improvement")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--tbins", type=int, default=3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--hm-div", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None,
                    help="override seed (train diverse ensemble members)")
    ap.add_argument("--enc-layers", type=int, default=3,
                    help="encoder depth (raise for capacity)")
    ap.add_argument("--context", type=int, default=0,
                    help="+/- windows of temporal context (0=single window). "
                         "Set --tbins to span it, e.g. --context 3 --tbins 7")
    # --- DVX-focused reweighting (multi-object / dim-object specialization) ---
    ap.add_argument("--dvx-weight", type=float, default=1.0,
                    help="oversample DVX windows by this factor (e.g. 3.0)")
    ap.add_argument("--evk4-weight", type=float, default=1.0,
                    help="down/upweight EVK4 windows (e.g. 0.5 so the bright, "
                         "dense sequence doesn't dominate)")
    ap.add_argument("--davis-weight", type=float, default=1.0)
    ap.add_argument("--dim-weight", type=float, default=0.0,
                    help="exponent for inverse-event-count weighting; sparse/dim "
                         "windows are sampled more (0=off, 0.5=moderate, 1=strong)")
    ap.add_argument("--dim-aug", action="store_true",
                    help="aggressive dim-object augmentation: event-drop down to "
                         "~10%% of events (vs 30%%) so the model trains on 2-5 event "
                         "objects like Stars3/Thuraya3. Pair with --augment.")
    ap.add_argument("--inject", action="store_true",
                    help="sensor-realistic domain randomization: harvest real object "
                         "crops from GT windows and paste them onto background-only "
                         "windows along a randomized trajectory (velocity/accel/"
                         "magnitude/polarity/hot-pixels/clutter/telescope-jitter/gaps). "
                         "Manufactures dim moving-object positives the transform augs "
                         "can't. Trajectory spans the full --context halo. Pair with "
                         "--augment; A/B against it. Off by default.")
    ap.add_argument("--inject-p", type=float, default=0.5,
                    help="P(convert a background window into a synthetic positive) "
                         "when --inject is set. Keep a real:synthetic mix (0.5 default).")
    ap.add_argument("--inject-conservative", action="store_true",
                    help="use the CONSERVATIVE injection preset (regularize, don't replace "
                         "the real prior): accel off, magnitude 0.40-1.10, gaps 0.10, mild "
                         "nuisances, min 3 center events, speed floor. The broad default "
                         "was falsified on Thuraya3 (-0.17). Pair with --inject-p 0.15.")
    ap.add_argument("--hard-neg", type=float, default=0.0,
                    help="online hard-negative mining weight: upweight the focal loss "
                         "on high-confidence STRICT-background cells (suppresses FPs "
                         "like Stars3 background stars). Try 1.5-2.0; 0=off. Pair with "
                         "--dvx-weight so the mining targets the noisy DVX field.")
    ap.add_argument("--iou-size", action="store_true",
                    help="replace the L1 size loss with a scale-free DIoU + hinge box "
                         "loss (hinge concentrates gradient on the IoU>=0.5 near-miss "
                         "cliff). A/B against L1; helps sensors whose boxes cluster near "
                         "the 0.5 threshold (DAVIS/Stars3). Off by default.")
    ap.add_argument("--iou-margin", type=float, default=0.15,
                    help="hinge margin for --iou-size: hinge is active below IoU "
                         "tau+margin (=0.65 at 0.15). Ablation knob. Requires --iou-size.")
    ap.add_argument("--iou-lambda", type=float, default=2.0,
                    help="hinge weight for --iou-size (0 = pure DIoU, no near-miss "
                         "hinge — isolates scale-invariance from boundary focus). "
                         "Requires --iou-size.")
    ap.add_argument("--time-surface", action="store_true",
                    help="fuse NeuTAR-RSO's 'TAR' Time-Surface channels: append 2 "
                         "polarity-split exponential-decay recency maps to the voxel "
                         "(C = tbins*2 -> tbins*2+2). Encodes local motion the raw "
                         "count bins wash out. A/B against the count-only voxel. "
                         "Off by default; requires retraining (input channels change).")
    ap.add_argument("--motion-comp", action="store_true",
                    help="fuse 2 GLOBAL-MOTION-STABILIZED channels (star-field lever, e.g. "
                         "Stars3): estimate per-time-bin global image-plane motion from the "
                         "event centroid, warp bins into the center frame, accumulate "
                         "polarity-split. Stars align/sharpen; a differently-moving RSO "
                         "smears -> the raw-vs-stabilized residual separates object from "
                         "moving stars. C = tbins*2 -> +2. Requires retraining.")
    ap.add_argument("--contrast-eq", action="store_true",
                    help="Contrast Mosaic (hist-eq piece, CS-YOLOv5): training-only voxel "
                         "contrast equalization -- rank-flatten the per-cell event-count "
                         "histogram so dim/low-count objects (Thuraya3) rise above the "
                         "background floor. Applied to a fraction of train windows; "
                         "inference untouched (0 CPU cost). A/B against the base.")
    ap.add_argument("--awm", action="store_true",
                    help="add the AWM channel-attention block (CS-YOLOv5 / SE-CBAM) before "
                         "the heads: global max+avg pool -> bottleneck MLP -> sigmoid gate "
                         "re-weighting feature channels (up-weight object channels, damp "
                         "star/noise). Near-identity at init, tiny CPU cost. A/B lever.")
    ap.add_argument("--siem", action="store_true",
                    help="add the Spatial Information Enhancement Module (CS-YOLOv5, "
                         "adapted for events) before the heads: horizontal 1x3 + vertical "
                         "3x1 directional convs, residual/zero-init so it's identity at "
                         "start. Event RSOs are directional streaks vs point-like stars; "
                         "this captures that. Optional architectural lever (small CPU cost). "
                         "Requires retraining; A/B against the base.")
    ap.add_argument("--min-radius", type=int, default=1,
                    help="floor for the heatmap Gaussian splat radius (cells). The "
                         "0.3*max(w,h) formula collapses to ~1 cell for a ~10 px object, "
                         "giving almost no positive signal; try 2-3 for small objects. "
                         "1 = current behavior.")
    args = ap.parse_args()

    device = (("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else args.device)
    seed = args.seed if args.seed is not None else DEFAULT_CONFIG.random_seed
    torch.manual_seed(seed)
    print(f"[device] {device}"
          + (f"  ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    # load once, split into aug-train / clean-val (shared events, no reload)
    full = WindowSet(args.data_dir, TRAIN_SEQUENCES, DEFAULT_CONFIG,
                     args.grid, args.tbins)
    tr_items, va_items = _split_items(full.items, args.val_frac, seed)
    # aggressive dim-object augmentation: drop to as low as 10% of events (default
    # 30%), applied more often, to synthesize the 2-5 event/window dim regime.
    dim_cfg = AugCfg(drop_p=0.85, drop_min=0.10, noise=0.5) if args.dim_aug else None
    # injection library: harvest real object crops + measure motion stats from the
    # TRAIN split only (never val) so synthetic positives never leak into validation.
    crop_lib = inject_cfg = None
    if args.inject:
        crop_lib = CropLibrary.from_windowset(
            full.events, tr_items, full.sensors, window_us=DEFAULT_CONFIG.window_us)
        inject_cfg = (InjectCfg.conservative(args.inject_p) if args.inject_conservative
                      else InjectCfg(p_inject=args.inject_p))
        print(f"[inject] {crop_lib.summary()}")
    train_ds = WindowSet(None, None, DEFAULT_CONFIG, args.grid, args.tbins,
                         augment=args.augment, context=args.context, _items=tr_items,
                         _events=full.events, _sensors=full.sensors, aug_cfg=dim_cfg,
                         time_surface=args.time_surface, motion_comp=args.motion_comp,
                         inject=args.inject, inject_cfg=inject_cfg, crop_lib=crop_lib,
                         contrast_eq=args.contrast_eq)
    val_ds = WindowSet(None, None, DEFAULT_CONFIG, args.grid, args.tbins,
                       augment=False, context=args.context, _items=va_items,
                       _events=full.events, _sensors=full.sensors,
                       time_surface=args.time_surface, motion_comp=args.motion_comp)
    print(f"[data] train={len(train_ds)} val={len(val_ds)}  aug={'ON' if args.augment else 'off'}")
    pin = device == "cuda"
    reweight = (args.dvx_weight != 1.0 or args.evk4_weight != 1.0
                or args.davis_weight != 1.0 or args.dim_weight > 0)
    if reweight:
        sw = {"DVX": args.dvx_weight, "EVK4": args.evk4_weight, "DAVIS": args.davis_weight}
        weights = []
        for it in tr_items:
            w = sw.get(sensor_for_sequence(it[0]).name, 1.0)
            if args.dim_weight > 0:                     # sparse windows -> higher weight
                n_ev = max(int(it[2]) - int(it[1]), 1)
                w *= (1000.0 / n_ev) ** args.dim_weight
            weights.append(max(w, 1e-6))
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        dl = DataLoader(train_ds, batch_size=args.batch, sampler=sampler,
                        num_workers=args.workers, drop_last=True, pin_memory=pin)
        print(f"[reweight] DVX×{args.dvx_weight} EVK4×{args.evk4_weight} "
              f"DAVIS×{args.davis_weight} dim^{args.dim_weight}  "
              f"(effective sampling; expected DVX share up ~{args.dvx_weight:.1f}x)")
    else:
        dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, drop_last=True, pin_memory=pin)
    vdl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                     num_workers=args.workers, pin_memory=pin)

    model = EventCenterNet(grid=args.grid, patch=args.patch, tbins=args.tbins,
                           dim=args.dim, hm_div=args.hm_div, enc_layers=args.enc_layers,
                           variant=args.variant, time_surface=args.time_surface,
                           motion_comp=args.motion_comp, siem=args.siem,
                           awm=args.awm).to(device)
    hm_size = model.hm
    print(f"[model] CenterNet-{args.variant.upper()} hm={hm_size} "
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M params")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    best_val = float("inf"); best_state = None; bad = 0
    cfg_blob = {"grid": args.grid, "patch": args.patch, "tbins": args.tbins,
                "dim": args.dim, "hm_div": args.hm_div, "variant": args.variant,
                "enc_layers": args.enc_layers, "context": args.context,
                "reweight": {"dvx": args.dvx_weight, "evk4": args.evk4_weight,
                             "davis": args.davis_weight, "dim": args.dim_weight,
                             "dim_aug": bool(args.dim_aug), "hard_neg": args.hard_neg},
                "iou_size": bool(args.iou_size),
                "iou_margin": args.iou_margin, "iou_lambda": args.iou_lambda,
                "min_radius": args.min_radius,
                "time_surface": bool(args.time_surface),
                "motion_comp": bool(args.motion_comp),
                "inject": bool(args.inject), "inject_p": args.inject_p,
                "siem": bool(args.siem), "contrast_eq": bool(args.contrast_eq),
                "awm": bool(args.awm)}
    if args.time_surface:
        print("[time-surface] TAR fusion ON: +2 exp-decay Time-Surface channels "
              f"(input C = {args.tbins * 2} -> {args.tbins * 2 + 2})")
    if args.hard_neg > 0:
        print(f"[hard-neg] online mining, focal upweight ×{args.hard_neg} on "
              "high-confidence strict-background cells")
    if args.iou_size:
        print(f"[iou-size] scale-free DIoU + hinge box loss (tau=0.5, margin={args.iou_margin}, "
              f"lambda={args.iou_lambda}, base=0.5) replacing L1 on (w,h) — "
              + ("pure DIoU (hinge off)" if args.iou_lambda == 0 else "gradient on the near-miss cliff"))
    if args.min_radius > 1:
        print(f"[min-radius] heatmap Gaussian splat radius floored at {args.min_radius} "
              "cells (restores positive signal for small objects)")
    if args.dim_aug:
        print("[dim-aug] aggressive event-drop (keep 10-100%), noise 0.5 — "
              "synthesizing the 2-5 event dim regime")
    if args.inject:
        print(f"[inject] injection-based domain randomization ON, p={args.inject_p} "
              "(real crops -> background windows, randomized trajectory + nuisances)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    for ep in range(args.epochs):
        t0 = time.perf_counter()
        tr_loss, tr_hm = _run_epoch(model, dl, hm_size, device, opt,
                                    hard_neg=args.hard_neg, iou_size=args.iou_size,
                                    iou_margin=args.iou_margin, iou_lambda=args.iou_lambda,
                                    min_radius=args.min_radius)
        va_loss, va_hm = _run_epoch(model, vdl, hm_size, device, opt=None,
                                    iou_size=args.iou_size,
                                    iou_margin=args.iou_margin, iou_lambda=args.iou_lambda,
                                    min_radius=args.min_radius)
        sched.step()
        improved = va_loss < best_val - 1e-4
        if improved:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
            torch.save({"state_dict": best_state, "cfg": cfg_blob}, args.out)
        else:
            bad += 1
        print(f"[ep {ep+1:2d}/{args.epochs}] train={tr_loss:.4f} val={va_loss:.4f} "
              f"(hm {va_hm:.4f}) {'*best*' if improved else f'no-improve {bad}/{args.patience}'} "
              f"({time.perf_counter()-t0:.0f}s)")
        if bad >= args.patience:
            print(f"[early-stop] no val improvement for {args.patience} epochs")
            break

    # ensure the best checkpoint is what's on disk
    if best_state is not None:
        torch.save({"state_dict": best_state, "cfg": cfg_blob}, args.out)
    print(f"[done] best val={best_val:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
