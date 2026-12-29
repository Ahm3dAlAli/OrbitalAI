#!/bin/sh
# OrbitSight deep-model container entrypoint — reproduces the winning pipeline
# (multi-window temporal-context CenterNet + TTA, per-sensor routed).
#
# Non-interactive, offline.  For every event file in the mounted dataset —
# Phase 1 (*_labeled_events.npy, 6 cols) or Phase 2 (*_events.npy, 5 cols) — it
# writes a <seq>_pred.txt prediction file, then (if GT is present) the frozen
# evaluator's Evaluation_Metrics.xlsx — all into the team output folder.
#
# Mounted paths (challenge spec):
#   /OrbitSight_dataset                       (read-only)  Phase 1 recordings + GT
#   /OrbitSight_dataset/Phase2_Testing_sets   (read-only)  Phase 2 unseen set
#   /work/teamName/DDMMYYYY                   (write)      predictions + scoring sheet
#
# Everything below is overridable via env vars (see docker run examples in the
# Dockerfile header).  Defaults reproduce the deployed real-time result on CPU
# (overall mAP 0.721, all sensors < 40 ms), one model per sensor via the router:
#   EVK4          -> g192_ctx_r3   (min-radius Gaussian floor; AP 0.891)
#   DAVIS, Stars3 -> g256_hn_iou   (grid-256 hard-neg + DIoU size loss; 0.783/0.677)
#   Thuraya3      -> g192_ctx_v2 + coasting Kalman   (0.534)
# Each has a fallback if the specific checkpoint is absent (g192_ctx_v2 / g256_hn).
set -e
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONUNBUFFERED=1
# Use all cores by default (0 is rejected by newer torch/libgomp -> noisy warnings).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc 2>/dev/null || echo 4)}"

DATASET="${ORBITSIGHT_DATASET:-/OrbitSight_dataset}"
TEAM="${ORBITSIGHT_TEAM:-OrbitalAI}"                # portal collects /work/<team>/DDMMYYYY
DATESTAMP="${ORBITSIGHT_DATE:-$(date +%d%m%Y)}"
OUT="${ORBITSIGHT_OUT:-/work/${TEAM}/${DATESTAMP}}"
DEVICE="${ORBITSIGHT_DEVICE:-cpu}"                 # cpu (portable, real-time) | cuda
TTA="${ORBITSIGHT_TTA:---tta}"                     # set to "" to disable TTA
# DVX/DAVIS base temporal detector — the 100-epoch g192_ctx_v2 (also the Thuraya3
# base, then coasted). Falls back to g192_ctx if v2 is absent.
if [ -z "${ORBITSIGHT_MODELS:-}" ] && [ -f models/g192_ctx_v2.pt ]; then
    MODELS="models/g192_ctx_v2.pt"
else
    MODELS="${ORBITSIGHT_MODELS:-models/g192_ctx.pt}"
fi
# EVK4 -> g192_ctx_r3 (min-radius: heatmap Gaussian floor helps the large bright
# object, EVK4 0.881->0.891). Distinct from the DVX/DAVIS base via the router.
# Falls back to the base MODELS if r3 is absent.
if [ -z "${ORBITSIGHT_EVK4_MODELS:-}" ] && [ -f models/g192_ctx_r3.pt ]; then
    EVK4_MODELS="models/g192_ctx_r3.pt"
else
    EVK4_MODELS="${ORBITSIGHT_EVK4_MODELS:-}"
fi
# DAVIS + Stars3 -> grid-256 hard-neg + scale-free DIoU size loss (g256_hn_iou:
# DAVIS 0.753->0.783, Stars3 0.651->0.677). Falls back to g256_hn, then to the base.
if [ -z "${ORBITSIGHT_G256_MODEL:-}" ] && [ -f models/g256_hn_iou.pt ]; then
    G256_MODEL="models/g256_hn_iou.pt"
else
    G256_MODEL="${ORBITSIGHT_G256_MODEL:-models/g256_hn.pt}"
fi
STARS_TOPK="${ORBITSIGHT_STARS_TOPK:-2}"
# Thuraya3 faint object -> coasting Kalman recall recovery (raw 0.524->0.534 on v2).
COAST="${ORBITSIGHT_COAST:-1}"; COAST_MAX="${ORBITSIGHT_COAST_MAX:-50}"

mkdir -p "${OUT}"
echo "[run_infer] dataset=${DATASET} out=${OUT} device=${DEVICE}"
echo "[run_infer] models=[${MODELS}] evk4=[${EVK4_MODELS:-<same>}] tta=${TTA:-off}"

# Fall back to whatever temporal-ish checkpoint is present if the default is absent.
first_present() { for m in "$@"; do [ -f "$m" ] && { echo "$m"; return; }; done; }
if [ -z "$(first_present $MODELS)" ]; then
    ALT="$(first_present models/g192_ctx_r3.pt models/g192_ctx_v2.pt models/g192_ctx.pt models/evt_centernet_aug.pt models/evt_centernet.pt)"
    [ -n "$ALT" ] && MODELS="$ALT" && echo "[run_infer] default model missing; using ${MODELS}"
fi

# List the sequence base-names of one split whose sensor matches $1 (grep token).
# Handles both Phase 1 (<seq>_labeled_events.npy) and Phase 2 (<seq>_events.npy)
# naming.  A Phase 1 file matches both globs, so strip the labeled suffix first
# and de-dup with sort -u.
seqs_for () { # $1 = split dir, $2 = sensor token (EVK4|DAVIS|DVX) or "" for all
    { for p in "$1"/*_labeled_events.npy "$1"/*_events.npy; do
        [ -e "$p" ] || continue
        b="$(basename "$p")"
        case "$b" in
            *_labeled_events.npy) b="${b%_labeled_events.npy}" ;;   # Phase 1
            *_events.npy)         b="${b%_events.npy}" ;;           # Phase 2
        esac
        if [ -z "$2" ] || echo "$b" | grep -qi "$2"; then echo "$b"; fi
      done; } | sort -u
}

# True if a split dir holds at least one Phase 1 or Phase 2 event file.
# (A plain `ls a b` exits non-zero if *either* glob is empty, so loop instead.)
has_events () {
    for p in "$1"/*_labeled_events.npy "$1"/*_events.npy; do
        [ -e "$p" ] && return 0
    done
    return 1
}

infer_split () {
    src="$1"
    has_events "$src" || return 0
    echo "[run_infer] inferring split: $src"
    if [ -n "$EVK4_MODELS" ]; then
        # Per-sensor router: EVK4 -> cross-grid, DAVIS/DVX -> temporal ensemble.
        NON_EVK4="$(seqs_for "$src" DAVIS) $(seqs_for "$src" DVX)"
        EVK4_SEQS="$(seqs_for "$src" EVK4)"
        tmp_main="${OUT}/.main"; tmp_evk4="${OUT}/.evk4"
        [ -n "$(echo $NON_EVK4)" ] && python3 scripts/infer_ensemble.py \
            --device "$DEVICE" $TTA --data-dir "$src" --out-dir "$tmp_main" \
            --models $MODELS --sequences $NON_EVK4
        [ -n "$(echo $EVK4_SEQS)" ] && python3 scripts/infer_ensemble.py \
            --device "$DEVICE" $TTA --data-dir "$src" --out-dir "$tmp_evk4" \
            --models $EVK4_MODELS --sequences $EVK4_SEQS
        python3 scripts/route.py --out-dir "$OUT" \
            --map EVK4="$tmp_evk4" DAVIS="$tmp_main" DVX="$tmp_main"
        rm -rf "$tmp_main" "$tmp_evk4"
    else
        # Single-ensemble mode: one detector set over every sequence.
        python3 scripts/infer_ensemble.py --device "$DEVICE" $TTA \
            --data-dir "$src" --out-dir "$OUT" --models $MODELS
    fi
}

# Process every split dir that is present (Phase 1 train/test + Phase 2), so a
# single mount can carry both.  Fall back to a flat layout only if none exist.
split_seen=0
for split in Training_sets Testing_sets Phase2_Testing_sets; do
    [ -d "${DATASET}/${split}" ] || continue
    infer_split "${DATASET}/${split}"
    split_seen=1
done
[ "$split_seen" = 0 ] && infer_split "${DATASET}"   # flat layout

# DAVIS + Stars3 -> grid-256 hard-negative model (overrides their predictions).
if [ -f "$G256_MODEL" ]; then
    for split in "${DATASET}/Testing_sets" "${DATASET}/Training_sets" "${DATASET}/Phase2_Testing_sets" "${DATASET}"; do
        [ -d "$split" ] || continue
        SEQS="$(seqs_for "$split" Stars3) $(seqs_for "$split" DAVIS)"
        [ -n "$(echo $SEQS)" ] || continue
        echo "[run_infer] DAVIS+Stars3 -> grid-256 hard-neg ($G256_MODEL, topk=$STARS_TOPK)"
        python3 scripts/infer_ensemble.py --device "$DEVICE" --topk "$STARS_TOPK" \
            --thresh 0.2 --data-dir "$split" --out-dir "$OUT" \
            --models "$G256_MODEL" --sequences $SEQS
    done
else
    echo "[run_infer] grid-256 hard-neg model ($G256_MODEL) absent -> keeping default"
fi

# Thuraya3 faint object -> coasting Kalman recall recovery (in place, on $OUT).
if [ "$COAST" = "1" ]; then
    for split in "${DATASET}/Testing_sets" "${DATASET}/Training_sets" "${DATASET}/Phase2_Testing_sets" "${DATASET}"; do
        [ -d "$split" ] || continue
        TH="$(seqs_for "$split" Thuraya3)"
        [ -n "$(echo $TH)" ] || continue
        echo "[run_infer] Thuraya3 -> coasting Kalman (max-coast=$COAST_MAX)"
        python3 scripts/kalman_coast.py --data-dir "$split" --pred-dir "$OUT" \
            --out-dir "$OUT" --max-coast "$COAST_MAX" --decay 0.92 --sequences $TH
    done
fi

# Required submission file: <sequence>_pred.txt (same tab-separated format as
# the internal <seq>_bb_windows_40ms.txt — identical columns/header).
echo "[run_infer] writing <sequence>_pred.txt files"
for f in "${OUT}"/*_bb_windows_40ms.txt; do
    [ -e "$f" ] || continue
    b="$(basename "$f")"; b="${b%_bb_windows_40ms.txt}"
    cp "$f" "${OUT}/${b}${ORBITSIGHT_PRED_SUFFIX:-_pred.txt}"
done

echo "[run_infer] generating Evaluation_Metrics.xlsx"
python3 scripts/evaluate_wrapper.py --dataset "${DATASET}" \
    --pred-dir "${OUT}" --excel-out "${OUT}/Evaluation_Metrics.xlsx" || \
    echo "[run_infer] (evaluation skipped — GT not available)"

# Portal format: one detection per row (sequence_id, window_start_timestamp_us,
# window_end_timestamp_us, x_centre, y_centre, w, h, class_id, confidence) as
# <sequencename>.txt, in the same collected folder.
echo "[run_infer] writing portal <sequencename>.txt files"
python3 scripts/to_portal_format.py --pred-dir "${OUT}" \
    --class-id "${ORBITSIGHT_CLASS_ID:-0}" || \
    echo "[run_infer] (portal conversion skipped)"

echo "[run_infer] done -> ${OUT}"
