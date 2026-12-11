# Warlord Re-benchmark After Upstream Sync & Search Chance-Node Fixes

## Context: What Changed

The baseline numbers in [docs/warlord_experiments.md](warlord_experiments.md) (measured on commit `12c0113`) were collected **before** merging upstream `bcollazo/catanatron` and applying upstream's search-tree chance-node fixes. Specifically, this branch (`sync-upstream-search-fixes`) brings in:

1. **Upstream `main` commits**:
   - `#362` deterministic discards (`DISCARD_RESOURCE` actions)
   - `#373` mobile-friendly UI
   - `#377` block road extension through opponent settlements
   - `#380` per-game `random.Random` (`state.random`) instead of module-global `random`
   - `#386` unified bot registry (`catanatron.registry.REGISTRY`) and typed `Params` dataclasses
2. **Upstream PR `#408` — Fix search chance nodes (`execute_spectrum`)**:
   - Previously, `execute_spectrum` put imagined outcomes in `Action.value` instead of passing an `ActionRecord`. The engine ignored `Action.value`, so:
     - **`BUY_DEVELOPMENT_CARD`** drew the **real top card** of `development_listdeck` on every branch — every bot using `execute_spectrum` (`WarlordPlayer`, `AlphaBetaPlayer`, `SmartIterativePlayer`, `EliteIterativePlayer`, `OverlordPlayer`) effectively **peeked at its next dev card** before deciding to buy.
     - **`ROLL`** rolled 11 fresh random dice from `state.random` and applied the 2..12 probability weights to random noise (while also consuming the live game's RNG stream during search).
   - Now every branch passes an explicit `ActionRecord`, so dev-card branches evaluate the true unknown-card distribution without peeking, and roll branches evaluate exact sums `2..12` without touching `state.random`.
3. **Upstream PR `#411` — Fix `MOVE_ROBBER` chance branches (`execute_spectrum`)**:
   - Previously, `MOVE_ROBBER` looped over all 5 `RESOURCES` at hardcoded weight `1/5` and swallowed `AssertionError` whenever the victim lacked that resource, returning un-mutated states still stuck at `ActionPrompt.MOVE_ROBBER` (which caused depth >= 2 search to recurse into robber moves again).
   - Now it iterates only over resources the victim holds, weighted by `count / hand_size`, and every branch advances cleanly to `PLAY_TURN`.
4. **Upstream PR `#400` — Cross-process seed reproducibility**:
   - Sorts `PLAY_YEAR_OF_PLENTY`, `MOVE_ROBBER`, `MARITIME_TRADE`, and dev-card spectrum sets so seeded games produce identical action logs regardless of `PYTHONHASHSEED`.

**Important interpretation note:** The old numbers included dev-card peeking, noisy roll expectations, and corrupted robber branches for **every** bot that calls `execute_spectrum` — including `WarlordPlayer`, `EliteIterativePlayer`, `OverlordPlayer`, `SmartIterativePlayer`, and `AlphaBetaPlayer` — so both sides of a search-vs-search matchup can shift. By contrast, `ValueFunctionPlayer` (`F`) does not use `execute_spectrum` (it evaluates 1-ply `game.copy().execute(action)` directly). **No decision or value-function logic was modified in any bot**; only mechanical registry/RNG adaptations were made.

---

## Arena Results (0.1 s budgets, 200 seat-swapped games each)

All new benchmarks were run with `scripts/arena.py` using default `--seed-start 1000` and 200 seat-balanced games (100 seeds x 2 seat orders for 1v1; 50 seeds x 4 seat rotations for 4p FFA). 95% confidence intervals are Wald CIs (`1.96 * sqrt(p * (1 - p) / 200)`).

### 1v1 Matchups

| Matchup (`scripts/arena.py` specs) | Before (95% CI) | After (95% CI) | After Record (W–L) | Delta | Avg VP (WL vs Opp) |
|---|---|---|---|---|---|
| `WARLORD:0.1` vs `F` | 72.0% ± 6.2% | **74.5% ± 6.0%** | 149–51 | +2.5 pp | 9.12 vs 6.58 |
| `WARLORD:0.1` vs `EI:0.1` | 75.5% ± 6.0% | **77.0% ± 5.8%** | 154–46 | +1.5 pp | 9.37 vs 6.35 |
| `WARLORD:0.1` vs `OVERLORD:0.1` | 74.5% ± 6.0% | **76.0% ± 5.9%** | 152–48 | +1.5 pp | 9.28 vs 6.39 |
| `WARLORD:0.1` vs `AB:2:contender:true` | 79.5% ± 5.6% | **85.0% ± 4.9%** | 170–30 | +5.5 pp | 9.63 vs 5.87 |

Zero draws/turn-limit games in all matchups. First-seat win rates: 49.5% (vs `F`), 53.0% (vs `EI`), 53.0% (vs `OVERLORD`), 47.0% (vs `AB`).

### 4-Player Free-for-All (`WARLORD:0.1 OVERLORD:0.1 EI:0.1 SI:0.1`, 200 games)

Fair share is 25.0%. Zero draws; first-seat win rate 27.5%.

| Player | Before (95% CI) | After (95% CI) | After Wins | Delta | Avg VP |
|---|---|---|---|---|---|
| `WARLORD:0.1` | 56.0% ± 6.9% | **54.5% ± 6.9%** | 109 / 200 | -1.5 pp | 8.78 |
| `OVERLORD:0.1` | 14.5% ± 4.9% | **11.5% ± 4.4%** | 23 / 200 | -3.0 pp | 6.20 |
| `EI:0.1` | 16.0% ± 5.1% | **16.5% ± 5.1%** | 33 / 200 | +0.5 pp | 6.04 |
| `SI:0.1` | 13.5% ± 4.7% | **17.5% ± 5.3%** | 35 / 200 | +4.0 pp | 6.25 |

### Takeaway on Strength

Warlord's advantage **holds completely** after removing dev-card peeking and fixing the dice and robber chance nodes:
- All 1v1 win rates are slightly higher (+1.5 to +5.5 pp, with each individual delta within or near the ~6 pp 95% CI, and every matchup decisively above 74%).
- In 4-player FFA, Warlord remains at **54.5% ± 6.9%** (vs 56.0% before, well within sampling noise and >2x fair share).
- In particular, Warlord's win rate against `F` (which never used `execute_spectrum`) rose from 72.0% to 74.5%, confirming Warlord's edge came from its plan-aware, leader-targeting value function and own-turn expectimax — not from dev-card peeking.

---

## Decision Timing (ms per Warlord Decision, Before vs After)

Measured on the same machine (Apple Silicon, Python 3.13.9, single-threaded) over 20 1v1 games (`WARLORD` vs `F`, seeds `1000..1019`), comparing commit `12c0113` (before merge & fixes) against this branch (after merge & fixes):

| Configuration | Metric | Before (`12c0113`) | After (fixed) | Change |
|---|---|---|---|---|
| **Budget 0.1 s** (`WARLORD:0.1`, `max_depth=6`) | All decisions — mean (median) | 32.48 ms (2.81 ms) [n=2056] | **29.09 ms (2.98 ms)** [n=2095] | -10.4% mean |
| **Budget 0.1 s** (`WARLORD:0.1`, `max_depth=6`) | Non-trivial (>1 action) — mean (median) | 61.94 ms (100.03 ms) [n=1078] | **53.65 ms (45.89 ms)** [n=1136] | -13.4% mean, -54.1% median |
| **Fixed depth 2** (`budget=10s`, `max_depth=2`) | All decisions — mean (median) | 15.44 ms (1.18 ms) [n=2197] | **4.24 ms (0.57 ms)** [n=1947] | **3.6x faster** |
| **Fixed depth 2** (`budget=10s`, `max_depth=2`) | Non-trivial (>1 action) — mean (median) | 27.96 ms (13.18 ms) [n=1213] | **8.22 ms (3.89 ms)** [n=1004] | **3.4x faster** |

**Why decisions are substantially faster after the fixes:**
1. **Robber fix (`#411`):** Previously, every `MOVE_ROBBER` node expanded all 5 resource types and swallowed exceptions on missing resources, leaving un-moved `MOVE_ROBBER` copies that depth >= 2 search recursively re-expanded across all robber tiles. Now `MOVE_ROBBER` expands only the 1–3 resources the victim actually holds and always advances to `PLAY_TURN`.
2. **Dice fix (`#408`):** Previously, each `ROLL` node drew 11 fresh random dice rolls, averaging `11/6 ≈ 1.83` sevens per roll node (each triggering expensive discard/robber branching, compounded by `#411`). Now each `ROLL` expands the exact 11 sums `2..12`, containing exactly one `7` branch.
3. Because fixed-depth search is ~3.4x faster, Warlord under a 0.1 s budget hits its 100 ms deadline far less often (median non-trivial decision drops from `100.03 ms` to `45.89 ms`), completing its full `max_depth=6` search more frequently.
