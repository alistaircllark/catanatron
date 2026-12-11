# Rust Warlord Port Report

Date: 2026-12-10
Branch: `rust-warlord` (branched from `custom-bots` at `12c0113`)
Host: Apple M2 (8 physical/logical cores: 4 performance + 4 efficiency), macOS (`aarch64-apple-darwin`), `rustc 1.100.1` (`cargo 1.100.1`), CPython 3.12.16.

## 1. Setup and Workspace Import

The Rust rollout engine workspace and its documentation were imported selectively from `upstream/plan/rust-rollout-engine` (`rust/`, `RUST_IMPLEMENTATION_PLAN.md`, `RUST_IMPLEMENTATION_CHECKLIST.md`, `RUST_EXECUTION_GUIDE.md`) without merging upstream Python or UI changes.

- All five workspace crates (`catanatron-core`, `catanatron-search`, `catanatron-bench`, `catanatron-bot`, `catanatron-python`) compile and pass `cargo test --workspace --release --manifest-path rust/Cargo.toml` cleanly on macOS.
- Upstream `rust/tools/export_fixtures.py` expects `State.discard_counts` (from upstream's Python refactor, not present in `custom-bots`), so the new parity exporter `rust/tools/export_warlord_fixtures.py` emits the identical `FixtureState` JSON schema with a compatibility helper for `discard_counts`. No Python bot or engine files were modified.

## 2. macOS Baseline Random-Game Benchmarks

Measured in release mode (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`), 4-player BASE map, `random` policy, seed `8600`, 5 timed batches.

| Engine / Workload | Threads | Games / Rollouts | Player intents | Intents/s | vs Python (63.1k) | vs ~65k ref |
|---|---:|---:|---:|---:|---:|---:|
| Python 4p random complete games (5 × 8) | 1 | 40 | 36,706 | 63,085 | 1.00× | 0.97× |
| Rust `games` complete random games (5 × 100) | 1 | 500 | 532,001 | 694,362 | 11.01× | 10.68× |
| Rust `parallel` fixed-root rollouts (5 × 2,048) | 1 | 10,240 | 10,261,370 | 712,499 | 11.29× | 10.96× |
| Rust `parallel` fixed-root rollouts (5 × 2,048) | 2 | 10,240 | 10,261,370 | 1,366,559 | 21.66× | 21.02× |
| Rust `parallel` fixed-root rollouts (5 × 2,048) | 4 | 10,240 | 10,261,370 | 2,596,226 | 41.15× | 39.94× |
| Rust `parallel` fixed-root rollouts (5 × 2,048) | 8 | 10,240 | 10,261,370 | 3,580,019 | 56.75× | 55.08× |

All 500 Rust complete games finished with 0 truncations (`Position` size: 232 bytes). Multi-threaded scaling reaches 3.64× on 4 threads (M2 performance cores) and 5.02× on 8 threads (4P + 4E).

## 3. Warlord Agent Architecture (`rust/crates/search/src/warlord.rs`)

Implemented as a new module in `catanatron-search` and wired additively into `AgentKind::Warlord` (`rust/crates/search/src/agents.rs`):

- **Search**: own-turn expectimax with iterative deepening under a time budget, beam width 6 at inner nodes (`depth > 1`) with depth-1 static prescoring, depth cap 6, depth-1 guaranteed completion (no deadline check on depth 1), and root reordering after each completed depth.
- **Exact chance semantics** (avoiding Python `execute_spectrum` bugs tracked in upstream PRs #408/#411):
  - **Dice**: enumerates the 11 sums `2..=12` weighted by `1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1 / 36` rather than 36 redundant pairs.
  - **Development-card buy**: expectation over all face-down cards unseen from the buyer's perspective (`dev_bank + sum(enemy.dev)`), never peeking at the real top of the deck. When all copies of a hypothetically drawn card sit in opponent hands, one copy is swapped with an available bank card before applying the checked transition so multi-buy turns remain card-conserving.
  - **Robber steal**: weighted by the victim's actual resource hand composition (`enumerate_outcomes`), not uniform 1/5 over all resources.
- **Action pruning (`warlord_prune`)**: keeps every `MoveRobber` move blocking at least one opponent and not the acting player (falling back to the full menu if none qualify), prunes 1-tile coastal initial settlements like `list_prunned_actions`, and relies on `generate_actions_with_context` already emitting only the best maritime trade rate per resource.
- **Value function (`warlord_value`, `warlord_value_terms`)**: exact `WARLORD_WEIGHTS`, single-pass tile production + robber suppression, threat-slope-weighted opponent production (`1 + 0.3 * enemy_visible_vp`), bitmask `u64` reachability levels 0 and 1 for the evaluating player only, and plan-aware hand progress terms (`city_progress`, `settlement_progress`, `road_progress`, `dev_progress`).

## 4. Value-Function Parity Results

`rust/tools/export_warlord_fixtures.py` played 16 seeded Python games (4p/3p/2p BASE and 4p TOURNAMENT, `WeightedRandomPlayer` and `RandomPlayer`) and exported **500 varied positions** (**1,810 `(position, seat)` evaluations**, including 15 terminal winning positions) to `rust/tests/fixtures/warlord-value-parity.jsonl`.

`rust/crates/bench/tests/warlord_parity.rs` imports every snapshot via `import_state`, compares total value and all 16 weighted terms against Python `warlord_value_fn` within relative tolerance `1e-9` (+ `1e-9` absolute), and runs two checks:

1. **Imported `FixtureState`** (uses `FixtureState.longest_road_length` imported from Python's `Board.road_lengths`):
   - **Positions**: 500 total — 429 matched across all seats, 71 had ≥1 excluded seat.
   - **Evaluations**: **1,603 matched**, **207 excluded**, **0 unattributed mismatches**.
   - **Matched precision**: max relative error `1.953e-16` (1 ULP of `f64`).
   - **Exclusion cause**: all 207 exclusions are strictly on `longest_road` and strictly caused by Python's stale setup road cache (`player_state["P{i}_LONGEST_ROAD_LENGTH"]` remains `0` during initial build phase because `apply_build_road` does not call `maintain_longest_road`, whereas `Board.road_lengths` holds the real length `1`, as documented in `rust/tools/export_fixtures.py:66-68`).
2. **Canonical Rust `longest_road_length`** (recomputes `position.longest_road_lengths` with `catanatron_core::longest_road_length`, matching live Rust simulations):
   - **Positions**: 500 total — 365 matched across all seats, 135 had ≥1 excluded seat.
   - **Evaluations**: **1,537 matched**, **273 excluded**, **0 unattributed mismatches**.
   - **Matched precision**: max relative error `1.953e-16`.
   - **Exclusion causes**:
     - `python-stale-setup-road-cache`: **207**
     - `D002-longest-road-entering-opponent-building` (`rust/docs/python-divergences.md`): **66**

### Per-Term Mismatch Breakdown (1,810 Evaluations)

| Term | Imported (all / unattributed) | Canonical Rust LR (all / unattributed) |
|---|---:|---:|
| `vps` | 0 / 0 | 0 / 0 |
| `enemy_max_vps` | 0 / 0 | 0 / 0 |
| `production` | 0 / 0 | 0 / 0 |
| `variety` | 0 / 0 | 0 / 0 |
| `enemy_production` | 0 / 0 | 0 / 0 |
| `reachable_production_0` | 0 / 0 | 0 / 0 |
| `reachable_production_1` | 0 / 0 | 0 / 0 |
| `buildable_nodes` | 0 / 0 | 0 / 0 |
| `num_tiles` | 0 / 0 | 0 / 0 |
| `hand_synergy` | 0 / 0 | 0 / 0 |
| `plan_value` | 0 / 0 | 0 / 0 |
| `hand_resources` | 0 / 0 | 0 / 0 |
| `discard_penalty` | 0 / 0 | 0 / 0 |
| `longest_road` | 207 / 0 | 273 / 0 |
| `hand_devs` | 0 / 0 | 0 / 0 |
| `army_size` | 0 / 0 | 0 / 0 |

Every non-longest-road term matches Python on **1,810 / 1,810 (100%)** of evaluations.

## 5. Warlord Search Speed Comparison

Measured with `warlord-bench` on Apple M2 (single thread, 4-player BASE games, `beam = 6`, 0 truncations):

| Configuration | Games | Non-trivial decisions | Mean ms/decision | Median ms/decision | p95 ms/decision | Nodes/s | Leaf evals/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python `WarlordPlayer` depth 2 (reference) | — | — | ~31.0 | — | — | — | — |
| Python `WarlordPlayer` depth 2 (this Mac, seeds 91–93) | 3 | 472 (+372 trivial) | 76.87 (42.99 incl. trivial) | 18.03 | 485.97 | — | — |
| **Rust Warlord depth 2 (no timeout)** | 50 | 9,153 (+5,407 trivial) | **0.398** (0.250 incl. trivial) | **0.118** | **1.766** | **291,405** | **261,826** |
| **Rust Warlord depth cap 6, 20 ms budget** | 20 | 3,223 (+2,015 trivial) | **6.921** | **1.258** | **20.013** | **396,241** | **324,014** |

- At fixed depth 2, Rust Warlord averages **0.398 ms** per non-trivial decision (**77.9× faster** than the ~31 ms reference figure and **193× faster** than the 76.87 ms same-machine Python non-trivial mean; 153× faster on median). All 50 four-player depth-2 games finished in **3.69 s** on 1 core (13.5 games/s).
- Under a 20 ms budget with depth cap 6, Rust Warlord completes **depth 6 on 74.7%** of non-trivial decisions (2,407 / 3,223), depth ≥ 5 on 79.9%, depth ≥ 4 on 88.7%, and depth ≥ 3 on 98.0% (only 2 / 3,223 stopped at depth 1).

## 6. Rust-Side Tournaments: Warlord vs. AlphaBeta (20 ms Budget)

Measured with `warlord-tournament` (reusing the 4-game seat-rotated block harness from `alpha-depth-tournament.rs`, BASE map, `OfficialSpiral`, 20 ms budget per decision, 4 worker threads on M2's 4 performance cores, `warlord` `max_depth = 6`, upstream `alphabeta` default `max_depth = 32`). Both tournaments completed all 400 games with **0 truncations**.

### Tournament A: 2v2 Alternating (`warlord, alphabeta, warlord, alphabeta`) — 400 games (265.1 s)

| Agent / Slot | Seats | Fair share | Wins | Win rate | 95% Wilson CI | Per-seat win rate | Wins by seat (S0, S1, S2, S3) |
|---|---:|---:|---:|---:|---|---:|---|
| **Warlord (combined)** | 2 | 50.0% | **323** | **80.75%** | [76.60%, 84.31%] | **40.38%** | [83, 77, 81, 82] |
| — Slot 0 (`warlord`) | 1 | 25.0% | 161 | 40.25% | [35.56%, 45.13%] | 40.25% | [40, 39, 41, 41] |
| — Slot 2 (`warlord`) | 1 | 25.0% | 162 | 40.50% | [35.80%, 45.38%] | 40.50% | [43, 38, 40, 41] |
| **AlphaBeta (combined)** | 2 | 50.0% | **77** | **19.25%** | [15.69%, 23.40%] | **9.63%** | [20, 14, 21, 22] |
| — Slot 1 (`alphabeta`) | 1 | 25.0% | 40 | 10.00% | [7.43%, 13.33%] | 10.00% | [10, 9, 10, 11] |
| — Slot 3 (`alphabeta`) | 1 | 25.0% | 37 | 9.25% | [6.79%, 12.49%] | 9.25% | [10, 5, 11, 11] |

Mean turns: 85.89, mean player actions: 314.51. Warlord wins **4.19×** as often per seat as upstream AlphaBeta.

### Tournament B: 1v3 (`warlord, alphabeta, alphabeta, alphabeta`) — 400 games (341.6 s)

| Agent / Slot | Seats | Fair share | Wins | Win rate | 95% Wilson CI | Per-seat win rate | Wins by seat (S0, S1, S2, S3) |
|---|---:|---:|---:|---:|---|---:|---|
| **Warlord (1 seat)** | 1 | 25.0% | **223** | **55.75%** | [50.85%, 60.54%] | **55.75%** | [59, 48, 59, 57] |
| **AlphaBeta (3 seats)** | 3 | 75.0% | **177** | **44.25%** | [39.46%, 49.15%] | **14.75%** | [49, 31, 53, 44] |
| — Slot 1 (`alphabeta`) | 1 | 25.0% | 63 | 15.75% | [12.51%, 19.64%] | 15.75% | [19, 9, 21, 14] |
| — Slot 2 (`alphabeta`) | 1 | 25.0% | 55 | 13.75% | [10.72%, 17.47%] | 13.75% | [14, 9, 17, 15] |
| — Slot 3 (`alphabeta`) | 1 | 25.0% | 59 | 14.75% | [11.61%, 18.56%] | 14.75% | [16, 13, 15, 15] |

Mean turns: 91.28, mean player actions: 333.42. Even 1-vs-3 against three upstream AlphaBeta seats, Warlord wins **55.75%** of 4-player games (3.78× per-seat win rate vs AlphaBeta), closely mirroring Python Warlord's 55–56% 4-player table win rates in `docs/warlord_experiments.md`.

## 7. Reproduction Commands

```bash
# Workspace tests (including Warlord unit tests and 500-position parity test)
cargo test --workspace --release --manifest-path rust/Cargo.toml
cargo test -p catanatron-bench --test warlord_parity --release --manifest-path rust/Cargo.toml -- --nocapture

# Regenerate Python parity fixtures
uv run python rust/tools/export_warlord_fixtures.py

# Baseline random-game benchmarks
cargo run --release --manifest-path rust/Cargo.toml -p catanatron-bench -- games --games 100 --players 4 --map BASE --policy random
cargo run --release --manifest-path rust/Cargo.toml -p catanatron-bench -- parallel --rollouts 2048 --players 4 --map BASE --policy random --threads 4

# Warlord speed benchmarks
cargo run --release --manifest-path rust/Cargo.toml -p catanatron-bench --bin warlord-bench -- 50 2 10000 6
cargo run --release --manifest-path rust/Cargo.toml -p catanatron-bench --bin warlord-bench -- 20 6 20 6

# 400-game seat-rotated tournaments (20 ms budget, 4 threads)
cargo run --release --manifest-path rust/Cargo.toml -p catanatron-bench --bin warlord-tournament -- 400 20 warlord,alphabeta,warlord,alphabeta 4 1800
cargo run --release --manifest-path rust/Cargo.toml -p catanatron-bench --bin warlord-tournament -- 400 20 warlord,alphabeta,alphabeta,alphabeta 4 1800
```
