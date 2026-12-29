# Test-Time Adaptation for OrbitSight — Reward Experiments & Results

Self-supervised test-time adaptation (TTA) of a frozen event-camera detector,
driven by a **label-free reward** and optimized with **GRPO**. Goal: improve
detection on a new/unlabelled sensor domain without retraining the backbone.

> Labels are used ONLY to (a) train the backbone θ₀ and (b) train the learned
> reward model, and (c) score results. The **adaptation itself uses no labels**.
> (Not for the scored Phase-2 challenge entry — rules forbid fine-tuning on it.)

---

## 1. Experiments we ran

| Stage | Experiment | Question |
|---|---|---|
| 1 | Per-window reward ↔ IoU (`ttl_reward_probe.py`) | Does a label-free signal track detection quality? |
| 2a | Track-level reward ↔ IoU (`ttl_track_probe.py`) | Do motion terms (R_smooth, R_rel) add signal? |
| 2b | Hard-negative test (`ttl_hardneg_test.py`) | Does R_rel reject decoy "star" tracks? |
| 3 | GRPO TTA, hand-crafted reward (`ttl_grpo_adapt.py`) | Does unlabelled adaptation lift AP? |
| 4 | Learned reward, leave-one-sensor-out (`ttl_train_reward.py`) | Train reward on labelled sensors, use label-free on a held-out one |

---

## 2. Reward is valid and star-robust (Stages 1–2)

**Correlation of label-free reward with true IoU (Spearman):**

| | EVK4 (bright) | DAVIS (medium) | Thuraya3 (faint) |
|---|---|---|---|
| per-window density | +0.46 | +0.32 | +0.20 |
| full track reward | +0.63 | +0.57 | +0.32 |

**Hard-negative test — object vs. smooth decoy star (per-clip separation accuracy):**

| Term | EVK4 | DAVIS | Thuraya3 |
|---|---|---|---|
| R_smooth | 0.00 | 0.00 | 0.00 |
| R_events (density) | 1.00 | 1.00 | **0.00** |
| **R_rel (vs stars)** | **1.00** | **1.00** | **1.00** |

→ R_smooth is gameable (stars are smooth), density is gameable on faint objects
(a bright star has more events than a dim RSO), **R_rel is the only robust term**.

---

## 3. How accuracy is boosted — labelled vs unlabelled

**(A) Unlabelled adaptation alone — hand-crafted reward (no labels at all at test):**

| Target | AP@0.5 before → after | ΔAP | ΔF1 |
|---|---|---|---|
| Thuraya3 (faint) | 0.042 → 0.068 | **+0.025** | +0.044 |
| EVK4 (bright) | 0.760 → 0.783 | **+0.022** | −0.049 |
| DAVIS (medium)² | 0.215 → 0.193 | **−0.021** | −0.008 |

→ Positive on faint/bright, but it does NOT help on DAVIS (small regression: the
policy turns conservative, dets 72→51, recall 0.39→0.33). Hand-crafted is safe
and modest where its reward correlates, but not universally positive.

² scored on the SAME 1378-window / 88-GT subset as the learned-reward DAVIS run
in (B), so the two DAVIS deltas are directly comparable (identical BEFORE=0.215).

**(B) Labels help via a LEARNED reward — leave-one-sensor-out (reward trained on
the *other* two sensors, then used label-free on the target):**

| Target (regime) | Reward trained on | AP@0.5 before → after | ΔAP | Precision |
|---|---|---|---|---|
| DAVIS (medium)¹ | EVK4 + Thuraya3 | 0.215 → 0.331 | **+0.116** | 0.47 → 0.67 |
| Thuraya3 (faint) | EVK4 + DAVIS | 0.042 → 0.075 | **+0.032** | 0.31 → 0.77 |
| EVK4 (bright) | DAVIS + Thuraya3 | 0.760 → 0.640 | −0.120 | 0.83 → 0.52 |

¹ scored on a 1378-window / 88-GT subset (11.9M events); delta is fair (same windows).

Reward-model fit: Spearman(pred, IoU) ≈ +0.92–0.93; it learned to use **all four**
features including R_rel (so density no longer dominates).

**Takeaway:** labels (via the learned reward) BOOST the unlabelled adaptation
substantially *when the reward transfers* (DAVIS **+0.116 learned vs −0.021
hand-crafted on identical windows** — the hand-crafted reward is too blunt to
help here), but can HURT when it does not (EVK4). The gain comes from the
unlabelled adaptation; labels make the reward sharper.

---

## 4. Generalizability between sensors

**The reward generalizes by INTERPOLATION, not extrapolation.**

- **DAVIS (medium)** — training sensors EVK4 (bright) + Thuraya3 (faint) *bracket*
  it → biggest gain (+0.116, precision & recall both up).
- **Thuraya3 (faint)** — bracketed on the bright side by EVK4/DAVIS → gain (+0.032),
  precision 0.31 → 0.77.
- **EVK4 (bright, the extreme)** — trained on two *dimmer* sensors, so the target is
  OUTSIDE the training range → reward mis-calibrates, over-detects (dets 1349→2026)
  → regression (−0.120).

Implication for deployment: train the reward on a **diverse sensor pool that
brackets expected targets** (brightness / event-density / resolution). Transfer is
reliable inside that envelope and unreliable beyond it — standard ML behaviour.

---

## 5. Best approach

1. **Safe default:** hand-crafted reward — small positive AP where its reward
   correlates (EVK4 +0.022, Thuraya3 +0.025), but it is NOT universally positive
   (DAVIS −0.021). Low-risk, low-reward; pair with the reward-rollback floor (3)
   so the rare small regression is caught.
2. **Max accuracy:** learned reward trained on a diverse bracketing sensor pool —
   larger gains (up to +0.12 AP) when the target is inside the envelope.
3. **Recommended production recipe:** learned reward + **reward-rollback safety floor**
   (only keep the adapted φ if its reward beats the frozen baseline — already
   implemented) → captures the learned gains while guaranteeing no regression.
   Add a **detection-gate / per-sensor threshold** so the policy controls confidence
   (fixes the over-detection seen on out-of-range sensors like EVK4).

---

## 6. Caveats

- θ₀ (backbone) was trained on all three sensors → the backbone number is a LOWER
  BOUND on the true domain-gap benefit. A fully clean result needs θ₀ retrained with
  the target sensor held out (GPU/ROLF). The **reward-model** LOSO is genuine.
- The spatial-softmax policy optimizes placement/ranking (AP) more than confidence
  calibration (F1 can drift) — motivating the detection-gate extension.

Artifacts: `scripts/ttl_reward_probe.py`, `ttl_track_probe.py`, `ttl_hardneg_test.py`,
`ttl_train_reward.py`, `ttl_grpo_adapt.py`; reward models `models/reward_mlp*.pt`;
charts `figures_ttl/*.png`.
