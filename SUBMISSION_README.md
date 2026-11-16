# OrbitSight — Team OrbitalAI — Validation Phase Submission

Resident Space Object (RSO) detection from event-camera streams. This README
documents the **training environment** and the **exact commands to reproduce the
submitted model weights from scratch**. The submitted Phase 2 Docker image uses
these same weights unchanged — only input loading and inference settings differ
between Phase 1 and Phase 2 (per the Phase 2 rules).

---

## 1. What is submitted

| Item | Location |
|------|----------|
| Model weights (used for both phases) | `models/g192_ctx_v2.pt`, `models/g192_ctx_r3.pt`, `models/g256_hn_iou.pt` |
| Phase 2 prediction files | `predictions/phase2/<sequence>_pred.txt` (3 files) |
| Docker entrypoint | `run_infer.sh` (CMD in `Dockerfile`) |
| Training source | full zipped repository |

Per-sensor router (inference):
- **EVK4** → `g192_ctx_r3` (grid-192, min-radius heatmap floor)
- **DAVIS / Stars3** → `g256_hn_iou` (grid-256, hard-neg + scale-free DIoU size loss)
- **DVX / Thuraya3** → `g192_ctx_v2` (grid-192 temporal-context base)

---

## 2. Training environment

Models were trained on a CUDA GPU box (group cluster "rolf").

| Component | Value |
|-----------|-------|
| OS | Ubuntu (Linux), CUDA 11.8 |
| GPU | NVIDIA RTX 2080 Ti (11 GB) — single GPU, `CUDA_VISIBLE_DEVICES=0` |
| Python | 3.11 (conda) |
| PyTorch | ≥ 2.1 (with `pytorch-cuda=11.8`) |
| Key deps | numpy ≥ 1.26, scipy ≥ 1.11, scikit-learn ≥ 1.3, pandas ≥ 2.0, openpyxl ≥ 3.1 |

Reproducible environment spec: [`environment.yml`](environment.yml).

```bash
conda env create -f environment.yml      # creates env 'orbitsight' (Python 3.11 + CUDA 11.8 PyTorch)
conda activate orbitsight
python3 -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> CPU-only note: the **inference** Docker image runs CPU-only and offline, with
> the pinned CPU dependency set in [`requirements.txt`](requirements.txt)
> (numpy/scipy/scikit-learn/pandas + PyTorch CPU). Training itself requires the
> GPU environment above.

Training is deterministic-seeded (`--seed 1`) with a 10% validation split and
early stopping (`--epochs 100 --patience 15`).

---

## 3. Reproduce training from scratch

Data must be laid out as `OrbitSight_Dataset/Training_sets/*_labeled_events.npy`
(Phase 1 format, 6 columns). See [`TRAINING_DATASET_SPEC.md`](TRAINING_DATASET_SPEC.md).

All three models share these common flags:

```
COMMON="--device cuda --workers 8 --patch 8 --dim 128 --tbins 7 --context 3 \
        --hm-div 2 --augment --epochs 100 --patience 15 --seed 1"
```

### 3.1 `g192_ctx_v2` — grid-192 temporal-context base (DVX / DAVIS / Thuraya3)

```bash
python3 scripts/train_centernet.py $COMMON \
    --grid 192 --batch 64 \
    --out models/g192_ctx_v2.pt
```

### 3.2 `g192_ctx_r3` — EVK4 model (min-radius heatmap floor)

```bash
python3 scripts/train_centernet.py $COMMON \
    --grid 192 --batch 64 --min-radius 3 \
    --out models/g192_ctx_r3.pt
```

### 3.3 `g256_hn_iou` — DAVIS + Stars3 model (grid-256, hard-neg + DIoU size loss)

```bash
python3 scripts/train_centernet.py $COMMON \
    --grid 256 --batch 40 \
    --dvx-weight 3.0 --evk4-weight 0.7 --hard-neg 2.0 --iou-size \
    --out models/g256_hn_iou.pt
```

Convenience wrappers that launch these in `screen` sessions on the GPU box:
`scripts/run_100ep.sh` (ctx_v2), `scripts/run_ctx_levers.sh` (ctx_r3),
`scripts/run_phase_a.sh` (hn_iou).

---

## 4. Run inference (reproduce predictions)

The single entrypoint `run_infer.sh` auto-detects **Phase 1** (`_labeled_events.npy`,
6 columns) and **Phase 2** (`_events.npy`, 5 columns) files and writes one
`<sequence>_pred.txt` per sequence (fixed 40 ms windows anchored at the first
event timestamp). CPU-only, offline.

```bash
# Phase 2 (dataset mounted at /OrbitSight_dataset/Phase2_Testing_sets/)
ORBITSIGHT_DATASET=/OrbitSight_dataset ORBITSIGHT_DEVICE=cpu sh run_infer.sh

# Local reproduction of the submitted Phase 2 predictions:
ORBITSIGHT_DATASET=Dataset/Phase_2 ORBITSIGHT_OUT=out ORBITSIGHT_DEVICE=cpu sh run_infer.sh
```

Docker:

```bash
docker build -t orbitsight .
docker run --rm \
    -v /path/to/OrbitSight_dataset:/OrbitSight_dataset:ro \
    -v /path/to/output:/work \
    orbitsight
# -> /work/OrbitalAI/DDMMYYYY/<sequence>_pred.txt
```

---

## 5. Model definition & key files

| File | Role |
|------|------|
| `orbitsight/evt_centernet.py` | CenterNet model (heatmap + size + offset heads) |
| `orbitsight/evt_model.py` | event → voxel-grid encoding (`voxelize`) |
| `orbitsight/data.py` | Phase 1/2 loading, 40 ms windowing, prediction writing |
| `orbitsight/augment.py` | training augmentations (see dataset spec) |
| `orbitsight/config.py` | per-sensor resolutions + routing + inference defaults |
| `scripts/train_centernet.py` | training script |
| `scripts/infer_ensemble.py` | ensemble + TTA inference |
| `run_infer.sh` | Docker entrypoint (both phases) |
