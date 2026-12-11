# Sage: a learned value that survives search (architecture plan, Dec 2026)

Owner of design: Claude (Opus). Implementation: delegated coding agents.
Results log: `docs/sage_experiments.md` (append-only, include negative results).

## Revision (10 Dec 2026): build Sage on the Rust engine

The Rust engine and Rust Warlord (`rust/crates/search/src/warlord.rs`,
docs/rust_warlord_arena.md) make rollouts ~11-57x and Warlord search ~80x
cheaper than Python, so everything below runs in Rust except training:

| Piece | Where |
|---|---|
| QBench roots, rollouts, eval metrics | Rust: new crate `rust/crates/sage` (binaries `qbench-build`, `qbench-eval`) |
| Rollout policy | Rust Warlord at depth 1 (deterministic, no deadline) |
| Features (v1 set + every `warlord_value_terms` term, unweighted) | Rust, `sage::features` |
| Training (logistic calibration + MLP residual, BCE + pairwise loss) | Python/torch, reading data that Rust writes as .npz or JSONL |
| Inference | Rust: a hand-written dense MLP loaded from JSON, zero allocations per call |
| Bot | `SageAgent` in Rust = Warlord search with the Sage leaf; exposed as `--policy sage` in the stdio bot, so it can play Python bots in `scripts/arena.py` |

Common random numbers come from per-rollout seeds in the Rust RNG. The Python
v1 net check (gate G0) stays: export its features from Rust and evaluate the
same JSON model in Rust. Leaf evaluation may cost at most 3x Warlord's
(Warlord: ~260k leaf evals/s per thread).

Information: the Rust `Position` gives search perfect information. QBench and
Rust-only tournaments are fine as long as every agent sees the same information. Arena games against Python
bots go through the stdio import, which already hides hidden information.

## Why v1 failed (from docs/warlord_experiments.md)

The v1 MLP (`warlord_features.py`, `train_value.py`) predicted winners well
(val log-loss 0.38, 81% acc) but lost 30-39% as Warlord's leaf value. Causes:

1. **Wrong target for the job.** Search needs values that *rank sibling
   positions within one turn*. Outcome regression over whole games barely sees
   within-turn differences (they are tiny next to "who is ahead").
2. **Off-policy data** from weak mixed bots.
3. **No offline ranking metric.** The only signal was 200+ game arenas, so
   every idea cost hours and noise dominated.

## Design

### Stage 1: QBench, the move-ranking benchmark (the gate for everything)

`scripts/qbench.py`

* **Roots**: positions where Warlord (0.05 s) is to move, sampled from 4p games
  (Warlord vs gauntlet seats: Warlord, Overlord, EliteIterative, F), skipping
  decisions with < 3 distinct actions after `warlord_prune`. Include initial
  placement roots (~15%) and keep them tagged as such.
* **Candidates**: Warlord's top-4 actions by its depth-1 score (+ 1 random other
  action, to test whether the evaluator can spot clearly bad moves).
* **Labels**: Q(a) = win rate over M rollouts after taking `a`. Rollout policy
  for all seats = greedy depth-1 Warlord (`MAX_DEPTH=1`, no time budget), which
  is cheap and the same for every action.
  **Common random numbers**: rollout k for every candidate uses the same seed
  (`random.seed(base + k)` right after `game.copy()` + action). The engine uses
  the global `random` module for dice/discards (game.py:118, apply_action.py).
  Verify that CRN really reduces variance (compare paired vs unpaired SE).
* Output: `data/qbench_{train,test}.jsonl.gz`, one row per root with the
  serialised game (or seed + action prefix to replay it), candidate actions,
  per-rollout outcomes.
* **Metrics** for any evaluator `V(game, color)`: choose
  argmax over candidates of the expectimax depth-1 value (use Warlord's
  `_q(..., depth=1)` machinery so chance nodes are handled the same way), then
  report **mean regret** = Q(best) - Q(chosen) and **top-1 agreement**, with a
  paired bootstrap 95% CI. Also report the regret of full Warlord search
  (0.05 s), uniform-random choice, and the oracle (0).
* **Validity check (required before Stage 2):** QBench must rank the v1
  learned net (`WarlordNetPlayer` model, if `data/warlord_value.json` exists, else
  retrain it with the existing scripts) as worse than the hand value, matching
  the arena. If it does not, the benchmark is broken; stop and report.

Budget: start at 300 test roots x 5 candidates x M=24. Measure seconds per
rollout first and scale so that the test set builds in about 1 hour on 7 workers.
The train set (Stage 2) is the same pipeline, larger, run overnight.

### Stage 2: the Sage value net (only after Stage 1 passes)

* **Features**: v1 features + every individual term of `warlord_value_fn`,
  unweighted (production, variety, enemy_production, reach0/1, buildable,
  owned tiles, hand_synergy, each plan-progress term with its can_city /
  can_settle gating, discard flag, road length, devs, knights). The net then
  sees everything the hand value sees.
* **Model**: logit V(s) = h(s) + f(s), where h is a logistic-regression fit of
  outcome on the *weighted hand-value terms* (calibrates Warlord's 1e14-scale
  value into logit space), and f is a small MLP (e.g. 96-64-32-1) whose final
  layer is zero-initialised, so at step 0 Sage ranks moves like the calibrated
  hand value.
* **Losses**: (a) BCE on outcome for on-policy self-play positions (Warlord
  4p self-play, plentiful); (b) **pairwise ranking loss on QBench-train
  siblings** (logistic loss on V(child_i) - V(child_j) for pairs whose Q
  difference is significant), weighted to dominate. (b) is the fix for cause 1.
* **Inference**: pure Python or numpy, measured in microseconds per call;
  report nodes/second vs the hand value. Leaf eval must stay under ~3x the hand
  value's cost (search depth 2 is all that matters, per the Warlord log).
* **Bot**: new file `catanatron/catanatron/players/sage.py`, `SagePlayer`
  subclasses `WarlordPlayer` and only swaps `value_fn`. CLI code `SAGE`.
  Register it in `cli_players.py` and `scripts/arena.py`.

### Gates

| Gate | Test | Pass |
|---|---|---|
| G0 | QBench builds; CRN verified; v1 net is worse than hand value | required |
| G1 | Sage regret on QBench-test < calibrated hand value, paired CI excludes 0 | required |
| G2 | Arena 1v1 Sage vs Warlord, 0.1 s, 400 seat-swapped games | lower CI > 50% |
| G3 | Arena 4p (Sage, Warlord, Overlord, EI), 0.1 s, 400 games | Sage > Warlord's share |

## Rules for implementers

* Do not modify `warlord.py`, `warlord_features.py` or any older bot
  (SmartIterative, EliteIterative, Overlord, Expansionist, HeuristicMCTS).
  New code goes in new files.
* At most 6 model/config variants may be tried against G1, and none may be
  tuned against arena results. Log every variant, including failures.
* Large data goes in `data/` (git-ignored). Put the scripts, the small model JSON and the logs in the repo.
* A gate that fails is a valid result: write it up and stop, don't rescue it
  quietly.

## Revision 2 (10 Dec 2026): QBench v2 after G0 failed

G0 failed (docs/sage_experiments.md): on v1 QBench the rebuilt v1 net tied
`hand`. Diagnosis: v1 QBench measured *depth-1 ranking over hand's own top-4*,
so (a) hand's prefilter hid most blunders and (b) it never exercised the
failure mode that matters, a learned leaf being exploited by multi-ply search.
Fixed in advance, before any new numbers:

* **Candidates**: the full `warlord_prune` menu, capped at 12 (if more, keep
  hand's top 6 + 6 uniformly random others). Q by CRN rollouts as before.
* **Evaluation inside search**: an evaluator picks its root action by
  running Warlord expectimax at **depth 2** (and separately depth 3) with that
  evaluator as the leaf, restricted to the candidates at the root.
  Baseline = depth-2 `hand`.
* **Ground truth that QBench must predict (G0b, new)**: actual play. In Rust,
  4p 2v2 seat-rotated tournaments at fixed depth 2: `warlord(leaf=v1)` vs
  `warlord(leaf=hand)`, 400 games. This shows whether the rebuilt v1 is
  actually bad in play. If it is not bad in play, G0's premise fails for this v1 and the
  validity check must use a leaf known to play badly (also include a
  deliberately broken control: hand with `city_progress`/`settlement_progress`
  zeroed, i.e. the stock-contender pathology).
* **G0 v2 passes** iff, for every leaf X in {v1, broken-control}, the sign of
  QBench-v2 regret(X) - regret(hand) at depth 2 matches the sign of its
  tournament result vs hand, and both are significant. Otherwise QBench is not
  predictive and we stop and use small tournaments directly (now cheap in Rust).
