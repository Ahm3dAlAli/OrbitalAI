# Training Dataset Specification — Team OrbitalAI

## 1. Datasets used

Training used **only the OrbitSight Phase 1 `Training_sets`** (the official
challenge training data). No external data, and **no Phase 2 data**, were used
for training — Phase 2 sequences are used for inference only.

Layout: `OrbitSight_Dataset/Training_sets/<sequence>_labeled_events.npy`
(Phase 1 format: `(N, 6)` = `x, y, polarity, timestamp_us, label, relative_timestamp_us`).

**16 training sequences** across three event sensors:

| Sensor | Resolution | Sequences |
|--------|-----------|-----------|
| EVK4 | 1280 × 720 | `2025_12_23_21_12_28_EVK4_mag5.2` |
| DAVIS | 346 × 260 | `DAVIS_COSMOS1933_18958`, `DAVIS_EGS_16908`, `DAVIS_Filtered_NOAA6_11416`, `DAVIS_RESURSDK1_29228`, `DAVIS_SL12RB2_15772`, `DAVIS_SL16RB_20625`, `DAVIS_SL16RB_26070`, `DAVIS_SL8RB` |
| DVX | 640 × 480 | `DVX_Filtered_ACS3_59588`, `DVX_Filtered_BlockDM_SLRB_32405`, `DVX_Filtered_NOAA15_25338`, `DVX_Filtered_NOAA16_26536`, `DVX_Filtered_NOAA6_11416`, `DVX_Filtered_Stars_`, `DVX_Filtered_Stars2_` |

A 10% slice of the training set is held out for validation / early stopping
(`--val-frac 0.1`, seeded `--seed 1`).

## 2. Preprocessing

1. **Windowing.** Each sequence is split into consecutive **40 ms** windows,
   anchored at the first event timestamp (same grid as evaluation).
2. **Voxelization.** Events in a window (plus temporal context of ±3 windows,
   `--context 3`, over `--tbins 7` time bins) are encoded onto a fixed spatial
   grid (`--grid 192` or `256`), split by polarity. Coordinates are normalized
   to the per-sensor resolution (`orbitsight/config.py`).
3. **Targets.** A Gaussian heatmap at each labelled object center, plus box
   size and sub-pixel offset regression (CenterNet).

## 3. Augmentation (`orbitsight/augment.py`, enabled with `--augment`)

Applied on-the-fly to training windows only (never validation):

| Augmentation | Probability | Range |
|--------------|-------------|-------|
| Horizontal flip | 0.5 | — |
| Vertical flip | 0.5 | — |
| **Event-drop** (dim-object simulation) | 0.6 | keep 30–100% of events |
| Scale about box center | 0.4 | 0.75× – 1.3× |
| Translate | 0.5 | ±12% of frame |
| Background-noise injection | 0.4 | up to 60% of current event count |
| Polarity flip | 0.2 | — |
| Timestamp jitter | 0.3 | ±5% of window duration |

Event-drop is the primary augmentation: random subsampling simulates dimmer
objects and improves recall on faint targets (Stars, Thuraya-class).

Per-sensor loss reweighting used for the grid-256 model only
(`--dvx-weight 3.0 --evk4-weight 0.7 --hard-neg 2.0`); the two grid-192 models
use uniform weights.

> The `--inject` / `--dim-aug` flags (aggressive synthetic injection) exist in
> the training script but were **off** for the submitted weights.
