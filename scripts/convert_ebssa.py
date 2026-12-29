#!/usr/bin/env python3
"""Convert the EBSSA dataset (Afshar et al., arXiv:1911.08730) into the
OrbitSight input contract so the frozen detector + GRPO TTA can run on it as
EXTERNAL VALIDATION.

EBSSA schema (confirmed against the Tonic loader `tonic.datasets.ebssa`):
  * One combined HDF5 file `labelled_ebssa.h5`; top-level keys = recordings.
  * Events under group `TD`: datasets `ts`, `x`, `y`, `p`.
      - MATLAB-origin, so x/y are 1-indexed  -> subtract 1 (Tonic does the same).
  * Ground truth under group `Obj` (when present): datasets `ts`, `x`, `y`, `id`.
      - These are OBJECT CENTROIDS over time, NOT boxes. EBSSA has no box sizes.

We therefore emit TWO ground-truth views and let the scorer pick:
  (1) `<rec>_centroids.txt`  — raw centroid GT (ws, we, cx, cy, id). The honest,
      box-synthesis-free target for a centroid-distance metric.
  (2) `<rec>_bb_windows_40ms.txt` — centroid + a SYNTHESIZED fixed box (--box-size,
      default 10 px, matching Tonic's convention) so the existing IoU@0.5
      `evaluate.py` path runs. This number must be reported WITH the box-size
      disclosed; it is not a native EBSSA label.

Output per recording (into --out-dir):
  <rec>_labeled_events.npy   (N,6) float64 [x, y, pol{0,1}, t_us, label, rel_t]
  <rec>_bb_windows_40ms.txt  TSV, challenge GT format (synthesized boxes)
  <rec>_centroids.txt        TSV, raw centroid GT (ws, we, cx, cy, id)

A `_resolution.json` manifest records each recording's inferred (w,h) so the
scorer/pipeline can route the correct Sensor instead of defaulting to EVK4.

Usage:
  python3 scripts/convert_ebssa.py --h5 labelled_ebssa.h5 --out-dir ebssa_converted
  python3 scripts/convert_ebssa.py --h5 labelled_ebssa.h5 --out-dir ebssa_converted \
      --only RECORDING_KEY --box-size 10
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

WINDOW_US = 40_000  # match the challenge 40 ms window


def _flat(ds) -> np.ndarray:
    """h5 dataset -> flat 1-D numpy (EBSSA stores many fields as (N,1))."""
    return np.asarray(ds).reshape(-1)


def _resolution(grp, x: np.ndarray, y: np.ndarray) -> tuple[int, int]:
    """Sensor resolution for the recording. EBSSA stores authoritative `xMax`/
    `yMax` datasets per recording (ATIS 304x240, DAVIS 240x180, ...); use them
    when present, else fall back to snapping the observed event-cloud max up to
    the nearest known sensor."""
    if "xMax" in grp and "yMax" in grp:
        xm = int(np.asarray(grp["xMax"]).reshape(-1)[0])
        ym = int(np.asarray(grp["yMax"]).reshape(-1)[0])
        if xm > 0 and ym > 0:
            return xm, ym
    xmax, ymax = int(x.max()) + 1, int(y.max()) + 1
    for w, h in ((240, 180), (304, 240), (346, 260), (640, 480), (1280, 720)):
        if xmax <= w and ymax <= h:
            return w, h
    return xmax, ymax


def convert_recording(key, grp, out_dir, box_size, ts_scale):
    td = grp["TD"]
    x = _flat(td["x"]).astype(np.float64) - 1.0     # MATLAB 1-indexed -> 0-indexed
    y = _flat(td["y"]).astype(np.float64) - 1.0
    p = _flat(td["p"]).astype(np.float64)
    t = (_flat(td["ts"]).astype(np.float64) * ts_scale)

    # guard against negative coords after the -1 shift
    x = np.clip(x, 0, None)
    y = np.clip(y, 0, None)
    pol = (p > 0).astype(np.float64)                # challenge convention {0,1}

    order = np.argsort(t, kind="stable")            # pipeline needs sorted ts
    x, y, pol, t = x[order], y[order], pol[order], t[order]
    t = t.astype(np.int64)

    w, h = _resolution(grp, x, y)
    dur_s = (t[-1] - t[0]) / 1e6 if t.size else 0.0

    # (N,6): [x, y, pol, t_us, label, rel_t] — label/rel_t unused at inference
    ev = np.zeros((x.shape[0], 6), dtype=np.float64)
    ev[:, 0] = x; ev[:, 1] = y; ev[:, 2] = pol; ev[:, 3] = t
    npy_path = os.path.join(out_dir, f"{key}_labeled_events.npy")
    np.save(npy_path, ev)

    # ----- ground truth from the Obj centroid track (if labelled) ----------- #
    n_gt = 0
    has_obj = "Obj" in grp
    if has_obj:
        obj = grp["Obj"]
        ox = _flat(obj["x"]).astype(np.float64) - 1.0
        oy = _flat(obj["y"]).astype(np.float64) - 1.0
        ots = (_flat(obj["ts"]).astype(np.float64) * ts_scale).astype(np.int64)
        oid = _flat(obj["id"]).astype(np.int64) if "id" in obj else np.zeros(ox.shape[0], np.int64)

        t0 = int(t[0]) if t.size else 0
        bb_rows, c_rows = [], []
        # bin every centroid sample into its 40 ms window, one row per (window,id)
        win_idx = (ots - t0) // WINDOW_US
        for wi in np.unique(win_idx):
            ws = t0 + int(wi) * WINDOW_US
            we = ws + WINDOW_US
            m = win_idx == wi
            for oid_v in np.unique(oid[m]):
                mm = m & (oid == oid_v)
                cx = float(np.mean(ox[mm])); cy = float(np.mean(oy[mm]))
                if not (0 <= cx < w and 0 <= cy < h):
                    continue
                bb_rows.append((ws, we, int(round(cx)), int(round(cy)), box_size, box_size))
                c_rows.append((ws, we, round(cx, 2), round(cy, 2), int(oid_v)))
        n_gt = len(bb_rows)

        with open(os.path.join(out_dir, f"{key}_bb_windows_40ms.txt"), "w", newline="") as f:
            wtr = csv.writer(f, delimiter="\t")
            wtr.writerow(["window_start_timestamp_us", "window_end_timestamp_us",
                          "center_x", "center_y", "width", "height"])
            wtr.writerows(bb_rows)
        with open(os.path.join(out_dir, f"{key}_centroids.txt"), "w", newline="") as f:
            wtr = csv.writer(f, delimiter="\t")
            wtr.writerow(["window_start_timestamp_us", "window_end_timestamp_us",
                          "center_x", "center_y", "obj_id"])
            wtr.writerows(c_rows)

    print(f"[ebssa] {key:40s} events={x.shape[0]:>10,}  {dur_s:6.1f}s  "
          f"res={w}x{h}  gt_boxes={n_gt}{'' if has_obj else '  (NO Obj group)'}")
    return {"res": [w, h], "events": int(x.shape[0]), "dur_s": round(dur_s, 2),
            "gt_boxes": n_gt, "labelled": has_obj}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="path to labelled_ebssa.h5")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", default=None, help="convert a single recording key")
    ap.add_argument("--box-size", type=int, default=10,
                    help="synthesized GT box side in px (DISCLOSE this; EBSSA has "
                         "no native box sizes). Tonic uses 10.")
    ap.add_argument("--ts-scale", type=float, default=1.0,
                    help="multiply raw ts to reach microseconds (1.0 if already us)")
    args = ap.parse_args()

    import h5py
    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {}
    with h5py.File(args.h5, "r") as f:
        keys = [args.only] if args.only else list(f.keys())
        print(f"[ebssa] {len(keys)} recording(s) from {args.h5}  "
              f"(box-size={args.box_size}px, ts-scale={args.ts_scale})")
        for k in keys:
            if k not in f:
                print(f"[ebssa] !! key not found: {k}"); continue
            try:
                manifest[k] = convert_recording(k, f[k], args.out_dir,
                                                args.box_size, args.ts_scale)
            except Exception as e:  # keep going; report at the end
                print(f"[ebssa] !! {k}: {type(e).__name__}: {e}")
                manifest[k] = {"error": f"{type(e).__name__}: {e}"}

    with open(os.path.join(args.out_dir, "_resolution.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    ok = sum(1 for v in manifest.values() if "error" not in v)
    lab = sum(1 for v in manifest.values() if v.get("labelled"))
    print(f"[ebssa] done: {ok}/{len(manifest)} converted, {lab} labelled. "
          f"Manifest -> {os.path.join(args.out_dir, '_resolution.json')}")


if __name__ == "__main__":
    main()
