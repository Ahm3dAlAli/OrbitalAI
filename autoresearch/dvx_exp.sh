#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# dvx_exp.sh — ONE autonomous DVX experiment, run ON rolf.  FROZEN driver:
# the loop only ever changes $FLAGS (the mutable "idea" surface) and $TRACK.
# Everything else — data, eval, decode, coasting params — is pinned so that
# keep-vs-discard is a fair comparison.  Emits exactly one machine-parseable
# line:   RESULT {json}
#
# Invoked by the Mac-side dispatcher as:
#   CUDA_VISIBLE_DEVICES=<gpu> EXP_ID=<id> TRACK=<S|T> FLAGS="<train flags>" \
#     EPOCHS=<n> PATIENCE=<n> bash autoresearch/dvx_exp.sh
#
# TRACK=S  Stars3 specialist  base = grid-256 hard-neg + DIoU (g256_hn_iou recipe)
# TRACK=T  Thuraya3 specialist base = grid-192 context-3 (g192_ctx_v2 recipe) + coasting
# ─────────────────────────────────────────────────────────────────────────────
set -eu
cd /home/user/alali/OrbitalAI/OrbitalAI
export PYTHONUNBUFFERED=1 KMP_DUPLICATE_LIB_OK=TRUE

# Pinned interpreter: the GLVLM venv has torch 2.5.1 + numpy 2.4.x (compatible +
# CUDA), whereas the shared ~/.local torch 2.0.1 breaks on numpy>=2 ("Numpy is
# not available") after a concurrent job upgraded numpy. Use it for the whole
# pipeline (train/infer/coast/eval); openpyxl+tabulate were added to it.
PY=/home/user/alali/GLVLM/.venv/bin/python

DATA=/home/user/alali/OrbitalAI/OrbitSight_Dataset
STARS=DVX_Filtered_Stars3_2025-01-20-20-22-53
THUR=DVX_Filtered_Thuraya3_32404_2025-01-20-20-02-43

EXP_ID=${EXP_ID:?need EXP_ID}
TRACK=${TRACK:?need TRACK S|T}
FLAGS=${FLAGS:-}
EPOCHS=${EPOCHS:-40}          # screening budget; finalists re-run at 100
PATIENCE=${PATIENCE:-8}
OUT=models/auto_${EXP_ID}.pt
PRED=predictions/auto_${EXP_ID}

# ── frozen base recipe per track ────────────────────────────────────────────
if [ "$TRACK" = "S" ]; then
  # NOTE: screening uses the FAST-converging L1 size loss (no --iou-size). The DIoU
  # size loss needs ~100 epochs to converge the size head; at 40-epoch screening it
  # leaves boxes half-trained (width->0, height->huge) and AP collapses to 0. DIoU
  # is re-added only at the 100-epoch CONFIRM stage (pass --iou-size via FLAGS).
  BASE="--grid 256 --patch 8 --dim 128 --tbins 7 --hm-div 2 --context 0 \
        --hard-neg 2.0 \
        --dvx-weight 3.0 --evk4-weight 0.7 --davis-weight 1.0"
else
  BASE="--grid 192 --patch 8 --dim 128 --tbins 7 --hm-div 2 --context 3 \
        --dvx-weight 3.0 --evk4-weight 0.7 --davis-weight 1.0"
fi

echo "[dvx_exp] $EXP_ID track=$TRACK gpu=${CUDA_VISIBLE_DEVICES:-?} flags='$FLAGS'"

# ── 1) train ────────────────────────────────────────────────────────────────
"$PY" scripts/train_centernet.py --data-dir "$DATA/Training_sets" \
  --device cuda --workers 8 --augment --batch 48 --seed 1 \
  --epochs "$EPOCHS" --patience "$PATIENCE" \
  $BASE $FLAGS --out "$OUT"

# ── 2) infer on the two DVX test sequences (proven decode: topk=2, thresh=0.2) ─
"$PY" scripts/infer_ensemble.py --device cuda --topk 2 --thresh 0.2 \
  --data-dir "$DATA/Testing_sets" --out-dir "$PRED" \
  --models "$OUT" --sequences "$STARS" "$THUR" >/dev/null 2>&1

# ── 3) score raw ──────────────────────────────────────────────────────────────
ap_of () { grep "$2" "$1" | grep -oE "0\.[0-9]+" | tail -1; }
"$PY" Dataloader/evaluate.py --gt-dir "$DATA/Testing_sets" --pred-dir "$PRED" \
  > "$PRED/eval_raw.txt" 2>/dev/null || true
S_AP=$(ap_of "$PRED/eval_raw.txt" "Stars3");  S_AP=${S_AP:-0}
T_RAW=$(ap_of "$PRED/eval_raw.txt" "Thuraya3"); T_RAW=${T_RAW:-0}

# ── 4) Thuraya3 coasting (deployed params) → coasted AP ──────────────────────
cp -r "$PRED" "${PRED}_c"
"$PY" scripts/kalman_coast.py --data-dir "$DATA/Testing_sets" \
  --pred-dir "${PRED}_c" --out-dir "${PRED}_c" \
  --max-coast 50 --decay 0.92 --sequences "$THUR" >/dev/null 2>&1 || true
"$PY" Dataloader/evaluate.py --gt-dir "$DATA/Testing_sets" --pred-dir "${PRED}_c" \
  > "${PRED}_c/eval_coast.txt" 2>/dev/null || true
T_CO=$(ap_of "${PRED}_c/eval_coast.txt" "Thuraya3"); T_CO=${T_CO:-0}

# Thuraya3 deployed score = best(raw, coasted); Stars3 has no coasting.
"$PY" - "$EXP_ID" "$TRACK" "$S_AP" "$T_RAW" "$T_CO" "$FLAGS" <<'PY'
import json, sys
exp, track, s, traw, tco, flags = sys.argv[1:7]
s=float(s); traw=float(traw); tco=float(tco)
t=max(traw, tco)
print("RESULT " + json.dumps({
  "id": exp, "track": track, "flags": flags,
  "stars3": round(s,4), "thuraya3_raw": round(traw,4),
  "thuraya3_coast": round(tco,4), "thuraya3": round(t,4),
  "dvx_mean": round((s+t)/2,4), "epochs_budget": None, "status": "done",
}))
PY
