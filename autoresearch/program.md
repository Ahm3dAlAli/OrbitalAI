# DVX AutoResearch — operating contract

Autonomous experiment loop to improve the two weakest OrbitSight sensors:
**DVX Stars3 (AP 0.677)** and **DVX Thuraya3 (0.534)**. Adapted from
karpathy/autoresearch: freeze measurement, expose one mutable surface, keep a
ledger, iterate propose→train→eval→keep until convergence.

## Objective
Maximize **mean(Stars3 AP, Thuraya3 AP)** on the frozen test sequences, while
**not regressing EVK4 (0.891) or DAVIS (0.783)**. The regression guard is
structural: candidates are DVX-specialist checkpoints routed *only* to the DVX
test sequences, so EVK4/DAVIS checkpoints and routing are never touched. A
candidate is adopted for a sensor only if it beats that sensor's current best.

## Frozen (never edit inside the loop)
- `Dataloader/evaluate.py` — the metric (AP@0.5). Immutable.
- `OrbitSight_Dataset/{Training,Testing}_sets` — data. Immutable.
- `autoresearch/dvx_exp.sh` — train→infer→coast→eval driver + decode (topk=2,
  thresh=0.2) and Thuraya3 coasting (max-coast 50, decay 0.92). Immutable.
- Base recipes: TRACK S = grid-256 hard-neg + DIoU (g256_hn_iou); TRACK T =
  grid-192 context-3 (g192_ctx_v2) + coasting.

## Mutable surface (the "idea")
Only the **train-flag string** passed to `dispatch.py launch`. Levers available
(see `scripts/train_centernet.py -h`): `--min-radius`, `--motion-comp`,
`--time-surface`, `--inject[-p]`, `--hard-neg`, `--iou-margin/--iou-lambda`,
`--context`, `--tbins`, `--grid`, `--dvx-weight`, `--dim-weight`, `--dim-aug`.

## Budget
- **Screen** at `--epochs 40 --patience 8` (~1.5 h/run) to rank ideas.
- **Confirm** finalists (any ★ in `status`) at `--epochs 100 --patience 15`.
- rolf has 8× RTX 2080 Ti — run a wave of up to ~6 in parallel across free GPUs.

## Loop (each tick)
1. `dispatch.py poll` — fold finished runs into the ledger.
2. `dispatch.py status` — read champions + what's been tried.
3. Propose the next idea(s) from the ledger: target the worse sensor, combine
   prior near-misses, avoid repeats (check `flags` already present). Prefer
   simple single-lever changes first; go "more radical" only when stalled.
4. `dispatch.py launch <S|T> <id> "<flags>"` to fill every free GPU.
5. Repeat.

## Keep / discard
- **Keep** (adopt) if `stars3 > best_stars3` or `thuraya3 > best_thuraya3`.
- Otherwise discard (the `.pt` stays on rolf but is not routed).
- Record every run regardless — negatives prune the search.

## Stop (convergence)
Stop when **2 consecutive waves** produce no new champion on either sensor, or a
target is hit (Stars3 ≥ 0.72, Thuraya3 ≥ 0.60). Report the final champions and
the projected 4-sensor mAP; do not loop forever.

## Rationale seeds (from results.json `dvx_levers`)
- Stars3: grid-256 separates the star field; hard-neg suppresses star FPs.
  Untried: `--min-radius 2/3` (tiny objects), `--motion-comp` (star-field
  residual), `--time-surface`. 
- Thuraya3: dim + low-recall; coasting already +0.03. Untried: wider
  `--context 5`, `--inject` domain randomization, `--dim-weight`, `--tbins 9`.
