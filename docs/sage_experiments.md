# Sage Experiment Log

Append-only log for Sage (`docs/sage_plan.md`). Negative results and failed gates are recorded in full.

---

## Stage 1 / G0: QBench in Rust & Validity Check (10 Dec 2026)

**Verdict: GATE G0 FAILED** (`v1` MLP regret vs `hand` is `+0.00022`, paired-bootstrap 95% CI `[-0.00183, +0.00218]`, which includes zero). Stopped before Stage 2 per `docs/sage_plan.md`.

### 1. Setup

- **Branch**: `sage-qbench` (branched from `custom-bots` at `3515609`).
- **Host**: Apple M2 (8 cores: 4 performance + 4 efficiency), macOS (`aarch64-apple-darwin`), `rustc 1.100.1`, CPython 3.12.16 (`.venv` with `numpy 2.5.5`, `torch 2.15.0`).
- **New crate**: `rust/crates/sage` (`catanatron-core`, `catanatron-search`, `flate2`, `serde`, `serde_json`, `stats_alloc` dev-dep):
  - `sage::features` (`sage-features-v1`): 67 features = 46 v1 features (`V1_FEATURE_NAMES`, exact mirror of `catanatron/catanatron/players/warlord_features.py`) + 21 unweighted `warlord_value_terms` features (`wt_terminal`, `wt_vps`, …, `wt_army_size`, which linearly reconstruct `warlord_value` on non-terminal positions to `< 1e-12`). Versioned manifest written next to data as `data/feature_names.json`.
  - `sage::mlp`: dense `f64` ReLU MLP loaded from JSON (`feature_names`, `mean`, `std`, `layers[{W, b}]`), rejecting mismatched `feature_names`, evaluating with **0 heap allocations per call** (verified with `stats_alloc`) and matching a numpy `float64` forward pass to `< 1e-12` (tested `< 1e-9`).
  - `sage::serde_types`: deterministic `RootReplay` (`BASE`, `OfficialSpiral`, `init_master_seed`, `init_game_index`, exact `(Action | Outcome)` step prefix, FNV-1a `position_hash`) verified on every load.
  - Binaries: `qbench-build`, `qbench-eval`, `v1-gen-data`.
- **Additive edits to existing crates** (no Python bot or engine files modified):
  - `rust/Cargo.toml`: added `"crates/sage"` to workspace `members` and `default-members`.
  - `rust/crates/search/src/warlord.rs`: parameterized internal `q_value_inner` / `v_value_inner` over a pluggable leaf closure (preserving `warlord_search` behavior identically) and added three public helpers:
    - `pub fn warlord_search_candidates(...)` — runs Warlord iterative deepening restricted to a candidate list at the root.
    - `pub fn warlord_q_value_with_leaf(...)` — evaluates Warlord expectimax Q-value with a caller-supplied leaf function.
    - `pub fn warlord_after_states(...)` — expands an action into `(probability, Position)` after-states using Warlord's exact chance semantics (11 dice sums, victim-hand theft weights, unseen dev-card pool).
  - `rust/crates/search/src/lib.rs`: re-exported `warlord_after_states`, `warlord_q_value_with_leaf`, `warlord_search_candidates`.
- **QBench dataset (`data/qbench_test.jsonl.gz`)**:
  - **2,000 independent roots** (300 initial-placement = 15.0%, 1,700 main-game = 85.0%), each sampled from its own independent 4-player BASE game played by deterministic Rust Warlord at fixed depth 2 (`beam = 6`, no deadline), requiring `>= 3` distinct actions after `warlord_prune`.
  - **Split-disjoint seeding**: `split_master_seed(split, cli_seed)` hashes `cli_seed` with distinct split tags (`Train` vs `Test`), guaranteeing disjoint boards and rollouts. Test split used `--split test --seed 2026` (`master_seed = 0xc204fd930c91f8b0`).
  - **Candidates**: top 4 actions by Warlord depth-1 expectimax score + 1 uniformly random other pruned action (or all pruned actions when `pruned.len() < 5`), totaling **9,189 candidates** (4.5945/root). Each candidate stores its exact after-state feature vectors with Warlord chance probabilities.
  - **Rollouts & Common Random Numbers (CRN)**: `M = 256` depth-1 Warlord rollouts (deterministic, no deadline) per candidate = **2,352,384 rollouts** (**0 truncations**). Rollout `k` uses three separate `SearchRng` streams derived from `(rollout_base_seed, k)` for dice, development-card draws, and robber thefts so every candidate sees the exact same dice sequence even when dev draws or steals diverge.
- **v1 baseline model (`models/v1_from_rust.json`)**:
  - Exported via `v1-gen-data --games 6000 --seed 500000 --sample-prob 0.05 --threads 8 --out data/v1_train.jsonl.gz` from mixed-strength 2p/4p Rust self-play (equal pool shares of Warlord d2, Warlord d1, upstream `ValueFunction`, `WeightedRandom`, `Random`): **293,628 samples × 46 v1 features** (6/6,000 games truncated, win rate `0.3306`).
  - Trained via `scripts/train_v1_from_rust.py` (`64-32-1` ReLU MLP, `BCEWithLogitsLoss`, `AdamW lr=2e-3 wd=1e-4`, 30 epochs, 85/15 game-disjoint tail split, matching `scripts/train_value.py`): **best val log-loss `0.3063`**, **val accuracy `86.0%`** (prior-only baseline `0.6335`).

---

### 2. Timings & Leaf Throughput

| Workload | Threads | Scale | Wall Time | Rate / Cost |
|---|---:|---|---:|---|
| Pilot rollout timing (`qbench-build`) | 1 | 4 roots × M=4 (76 rollouts) | 0.44 s (0.30 s rollouts) | 3.96 ms/rollout |
| Pilot rollout timing (`qbench-build`) | 8 | 40 roots × M=32 (5,952 rollouts) | 4.79 s (4.50 s rollouts) | 0.755 ms wall/rollout (1,324/s) |
| **QBench test build** (`data/qbench_test.jsonl.gz`, 1.6 MB) | 8 | 2,000 roots × 9,189 cands × M=256 (2,352,384 rollouts, 0 trunc) | **23m 08s** (1,387.9 s; 13.6 s sampling, 1,370.3 s rollouts) | **0.583 ms wall/rollout** (1,717/s; ~4.66 cpu-ms/rollout) |
| Mixed v1 data export (`v1-gen-data`) | 8 | 6,000 games → 293,628 samples | 23.6 s | 254 games/s |
| v1 MLP training (`train_v1_from_rust.py`) | CPU | 293,628 samples × 30 epochs | ~12 s | best epoch 1 |
| `qbench-eval` root replay & hash verification | 1 | 2,000 roots | 0.145 s | 13,800 roots/s |
| `qbench-eval --evaluator warlord_search` (5 ms budget) | 1 | 2,000 roots (mean depth 5.31) | 3.94 s | 1.97 ms/root |
| Standalone `hand` (`warlord_value`) leaf benchmark | 1 | 12,724 leaves repeated ≥ 1 s | 1.0 s | **2,132k–2,229k leaf evals/s** (~0.45 µs/leaf) |
| Standalone `mlp` (`v1_from_rust.json`, `46→64→32→1`, `f64`, 0 alloc) | 1 | 12,724 leaves repeated ≥ 1 s | 1.0 s | **464.6k leaf evals/s** (~2.15 µs/leaf; **4.59×** `warlord_value`) |

*(Note: standalone `mlp` at 464.6k leaf evals/s already exceeds Warlord's ~260k/s full-search leaf rate, though it is 4.59× the standalone `warlord_value` cost in `f64`; `f32` inference would be needed if strict `< 3×` standalone leaf cost is required in Stage 2.)*

---

### 3. CRN Verification (`data/qbench_test.jsonl.gz`)

Measured across all **17,077** unordered candidate pairs within the 2,000 test roots (`M = 256` rollouts/candidate):

| Metric | Value |
|---|---:|
| Candidate pairs | 17,077 |
| Mean paired SE of `Q(a_i) - Q(a_j)` | **0.02088** |
| Mean unpaired SE of `Q(a_i) - Q(a_j)` | **0.02731** |
| RMS paired SE | **0.02413** |
| RMS unpaired SE | **0.03080** |
| **CRN variance ratio (`Var_paired / Var_unpaired`)** | **0.6140** (38.6% variance reduction, 1.63× effective rollouts) |
| CRN SE ratio (`SE_paired / SE_unpaired`) | **0.7836** |
| Mean within-pair outcome correlation | **+0.3676** |

CRN verification **succeeds**: sharing per-rollout RNG streams substantially reduces pairwise Q-difference variance, and unit test `crn_gives_identical_dice_across_candidates` verifies bit-identical dice sequences across candidates.

---

### 4. QBench-Test Evaluation Metrics (2,000 Roots, 10,000 Paired Bootstrap Resamples)

#### Overall (N = 2,000 roots)

| Evaluator | Mean Regret | Δ Regret vs `hand` (95% CI) | Excludes 0? | Top-1 Agreement | Δ Top-1 vs `hand` (95% CI) |
|---|---:|---:|:---:|---:|---:|
| `warlord_search` (5 ms, d=5.31) | **0.03268** | **-0.00617** `[-0.00810, -0.00438]` | Yes (better) | **44.10%** | **+4.10 pp** `[+2.85, +5.35]` |
| `hand` (depth-1 `warlord_value`) | **0.03885** | 0.00000 (baseline) | — | **40.00%** | 0.00 pp (baseline) |
| `v1` (`mlp:models/v1_from_rust.json`) | **0.03908** | **+0.00022** `[-0.00183, +0.00218]` | **No** | **39.95%** | **-0.05 pp** `[-2.05, +1.95]` |
| `random` (exact uniform) | **0.04742** | **+0.00856** `[+0.00633, +0.01088]` | Yes (worse) | **33.20%** | **-6.80 pp** `[-8.69, -4.87]` |

#### Initial Placement Split (N = 300 roots)

| Evaluator | Mean Regret | Δ Regret vs `hand` (95% CI) | Excludes 0? | Top-1 Agreement | Δ Top-1 vs `hand` (95% CI) |
|---|---:|---:|:---:|---:|---:|
| `warlord_search` (5 ms) | 0.06742 | -0.00706 `[-0.01556, +0.00073]` | No | 43.00% | +0.67 pp `[-2.00, +3.67]` |
| `hand` | 0.07448 | 0.00000 | — | 42.33% | 0.00 pp |
| `v1` (`mlp:models/v1_from_rust.json`) | 0.07427 | -0.00021 `[-0.00773, +0.00712]` | No | 39.33% | -3.00 pp `[-6.33, +0.33]` |
| `random` | 0.10384 | +0.02936 `[+0.01815, +0.04077]` | Yes (worse) | 29.91% | -12.42 pp `[-18.07, -6.93]` |

#### Main Game Split (N = 1,700 roots)

| Evaluator | Mean Regret | Δ Regret vs `hand` (95% CI) | Excludes 0? | Top-1 Agreement | Δ Top-1 vs `hand` (95% CI) |
|---|---:|---:|:---:|---:|---:|
| `warlord_search` (5 ms) | 0.02655 | -0.00601 `[-0.00772, -0.00443]` | Yes (better) | 44.29% | +4.71 pp `[+3.35, +6.12]` |
| `hand` | 0.03257 | 0.00000 | — | 39.59% | 0.00 pp |
| `v1` (`mlp:models/v1_from_rust.json`) | 0.03287 | +0.00030 `[-0.00164, +0.00227]` | No | 40.06% | +0.47 pp `[-1.82, +2.76]` |
| `random` | 0.03746 | +0.00490 `[+0.00331, +0.00652]` | Yes (worse) | 33.78% | -5.80 pp `[-7.73, -3.84]` |

---

### 5. Gate G0 Analysis: Why G0 Failed

Gate G0 requires `v1` to have clearly worse regret than `hand` with a 95% CI excluding zero, matching `v1`'s 30–34% arena collapse in `docs/warlord_experiments.md`. On `data/qbench_test.jsonl.gz`, `v1` tied `hand` (`+0.00022`, CI `[-0.00183, +0.00218]`), so **G0 FAILS**.

Per-phase and action-pair diagnostics on the 2,000 roots reveal why (confirmed identically in Rust and Python/numpy; `v1` disagreed with `hand` on 48.4% of roots and picked the random-extra candidate on only 3.5%):

| Phase | Roots | Disagreed | `hand` Regret | `v1` Regret | `v1 - hand` | `random` Regret |
|---|---:|---:|---:|---:|---:|---:|
| `PostRoll` | 1,052 | 554 (52.7%) | 0.04160 | 0.04064 | -0.00096 | 0.04652 |
| `Discard` | 312 | 203 (65.1%) | 0.00967 | 0.01351 | **+0.00384** | 0.01621 |
| `Robber` | 269 | 126 (46.8%) | 0.02050 | 0.02331 | **+0.00280** | 0.02461 |
| `SetupRoad` | 155 | 0 (0.0%) | 0.03178 | 0.03178 | 0.00000 | 0.03765 |
| `SetupSettlement` | 145 | 45 (31.0%) | 0.12012 | 0.12029 | +0.00016 | 0.17459 |
| `PreRoll` | 51 | 36 (70.6%) | 0.05369 | 0.04680 | **-0.00689** | 0.05033 |
| `FreeRoad` | 16 | 4 (25.0%) | 0.02051 | 0.01538 | -0.00513 | 0.03105 |

Three mechanisms combine to mask `v1`'s arena failure under the Stage 1 QBench protocol:

1. **Depth-1 `hand` has severe 1-ply horizon blind spots (`EndTurn` vs `BuildRoad` / `PlayKnight`)**:
   - `WARLORD_WEIGHTS` was tuned for multi-ply search (`warlord_search` beats depth-1 `hand` by `-0.00617`). At depth 1, `hand` cannot see the robber placement after `PlayKnight` (scoring `PlayKnight` as `-hand_devs + army_size = -3e4 + 1e4 = -2e4`), and when `can_settle` is true, spending Wood+Brick on a road loses `0.5 * settlement_progress = -2e4`.
   - On `PostRoll` disagreements, `v1` IS clearly worse than `hand` on tactical builds/trades (`BuildSettlement -> BuildRoad`: `-0.0272` over N=20; `EndTurn -> MaritimeTrade`: `-0.0141` over N=44; `BuyDev -> EndTurn`: `-0.0144` over N=13; `MaritimeTrade -> MaritimeTrade`: `-0.0106` over N=124), and worse on `Discard` (`+0.00384`) and `Robber` (`+0.00280`).
   - However, `v1` recovers almost the exact same total regret on depth-1 `hand`'s horizon blind spots: `EndTurn -> BuildRoad` (`+0.0218` over N=99), `EndTurn -> PlayKnight` (`+0.0518` over N=12), and `PreRoll` (`+0.0069` over N=51, where even `random` beats depth-1 `hand`).
2. **Candidate pre-filtering to `hand`'s top-4 + 1 random shields `v1`**:
   - In a real game, a `PostRoll` turn exposes 10–40 legal actions (including destructive maritime trades and wasted builds). Restricting QBench candidates to `hand`'s top-4 + 1 random filters out most of the blunder menu before `v1` ever sees it.
3. **Depth-1 QBench does not measure multi-ply search exploitation**:
   - In `docs/warlord_experiments.md`, `WarlordNetPlayer` collapsed to 30–34% when `v1` served as the leaf of **multi-ply expectimax** (depth 2–6), where search actively amplifies leaf artifacts across multi-step trade/build chains, whereas initial placement alone scored 51% (consistent with our `SetupSettlement` tie `0.12029` vs `0.12012`).

**Implication for redesigning Stage 1 (if pursued next)**: to catch a `v1`-style failure, QBench likely needs (a) evaluation inside depth-2+ search (or over the full `warlord_prune` menu without top-4 `hand` pre-filtering), and/or (b) depth-2 `hand` as the reference baseline so 1-ply horizon artifacts (`PlayKnight`, `BuildRoad`) do not inflate `hand`'s baseline regret.

---

### 6. Train-Split Command & Time Estimate (Not Executed)

Based on the measured 8-thread throughput (`0.583 ms wall/rollout`, `4.5945` candidates/root, `6.8 ms/root` sampling):

```bash
./rust/target/release/qbench-build \
  --split train \
  --roots 10000 \
  --candidates 5 \
  --rollouts 128 \
  --threads 8 \
  --seed 2026 \
  --out data/qbench_train.jsonl.gz
```

- **Estimated rollouts**: ~5,881,000 rollouts (`10,000 × 4.5945 × 128`).
- **Estimated wall time on 8 threads (Apple M2)**: **~58 minutes** (~68 s root sampling + ~57.1 min CRN rollouts).
- *(Scaling reference: `20,000 roots × 5 × M=128` ≈ 1.95 h; `20,000 roots × 5 × M=64` ≈ 0.98 h.)*

---

### 7. Tests & Reproduction Commands

All workspace and `sage` tests pass in release mode (`cargo test --workspace --release --manifest-path rust/Cargo.toml`):
- `sage::qbench::tests::root_replay_reproduces_exact_position` — exact `GameContext` + `Position` replay & hash match.
- `sage::qbench::tests::crn_gives_identical_dice_across_candidates` — identical dice traces across distinct candidates under CRN.
- `sage::qbench::tests::eval_argmax_is_correct_on_synthetic_case` — synthetic argmax, regret, top-1, and exact uniform-random verification.
- `sage::tests::mlp_numpy_parity::mlp_json_matches_numpy_forward_pass_to_1e_9` — 46→64→32→1 JSON MLP matches numpy `float64` forward pass to `< 1e-12`.
- `sage::tests::mlp_zero_alloc::mlp_eval_performs_zero_heap_allocations` — verified 0 heap allocations over 200 evaluations via `stats_alloc`.
- `sage::features::tests::unweighted_warlord_terms_reconstruct_warlord_value_exactly` — unweighted `wt_*` terms match `warlord_value` to `< 1e-12`.

```bash
source $HOME/.cargo/env
cargo test --workspace --release --manifest-path rust/Cargo.toml
cargo build --release --manifest-path rust/Cargo.toml -p sage

./rust/target/release/qbench-build --split test --roots 2000 --candidates 5 --rollouts 256 --threads 8 --seed 2026 --out data/qbench_test.jsonl.gz
./rust/target/release/v1-gen-data --games 6000 --seed 500000 --sample-prob 0.05 --threads 8 --out data/v1_train.jsonl.gz
.venv/bin/python scripts/train_v1_from_rust.py data/v1_train.jsonl.gz --out models/v1_from_rust.json --epochs 30 --seed 42

./rust/target/release/qbench-eval --data data/qbench_test.jsonl.gz --evaluator hand --bench-leaf-ms 1000
./rust/target/release/qbench-eval --data data/qbench_test.jsonl.gz --evaluator warlord_search --search-budget-ms 5
./rust/target/release/qbench-eval --data data/qbench_test.jsonl.gz --evaluator random
./rust/target/release/qbench-eval --data data/qbench_test.jsonl.gz --evaluator mlp:models/v1_from_rust.json --bench-leaf-ms 1000
```

---

## Stage 1b / G0 v2: Full-Menu Multi-Ply QBench v2 & G0b Tournaments (10 Dec 2026)

**Verdict: GATE G0 v2 FAILED.** In G0b ground-truth Rust tournaments (4p 2v2, fixed depth 2, no deadline, 400 games each), both `v1` (`24.0%`, 95% Wilson CI `[20.1%, 28.4%]`) and the deliberately broken control `broken` (`28.0%`, 95% Wilson CI `[23.8%, 32.6%]`) lose decisively to `hand` (`76.0%` and `72.0%`). On QBench v2 (1,500 roots, `--menu full`, `M = 128`), neither leaf has a statistically significant regret penalty vs `hand` at depth 2 (`v1`: `+0.00048`, 95% CI `[-0.00204, +0.00311]`; `broken`: `+0.00055`, 95% CI `[-0.00087, +0.00199]`) or at depth 3 (`v1`: `-0.00038`, 95% CI `[-0.00333, +0.00253]`; `broken`: `+0.00107`, 95% CI `[-0.00046, +0.00263]`). Per Revision 2 of `docs/sage_plan.md`, QBench is not predictive of play strength; stop using QBench as a gate and use small Rust fixed-depth tournaments directly (~5 s per 400 games on 8 threads).

### 1. Setup & Code Changes

- **Branch**: `sage-qbench-v2` (branched from `custom-bots` at `29e221f`).
- **Additive additions to `rust/crates/search`** (no Python bots or engine rules modified):
  - `warlord_search_with_leaf` and `warlord_search_candidates_with_leaf` in `rust/crates/search/src/warlord.rs` (re-exported in `lib.rs`): deterministic fixed-depth Warlord expectimax (`use_deadline = false`) with a caller-supplied leaf, using the exact same `warlord_prune` and `beam = 6` inner-node semantics as `warlord_search`.
- **Updates to `rust/crates/sage`**:
  - `qbench-build --menu full`: selects the full `warlord_prune` menu capped at 12 candidates (when `pruned.len() > 12`, keeps `hand`'s top 6 by depth-1 expectimax plus 6 uniformly random others sampled without replacement, seeded per root). Keeps 3-stream CRN depth-1 Warlord rollouts.
  - `qbench-eval --search-depth 1|2|3` and `--evaluator broken`: evaluates `hand`, `mlp:<path>`, or `broken` (`WARLORD_WEIGHTS` with `city_progress = 0.0` and `settlement_progress = 0.0`) via fixed-depth Warlord expectimax restricted to the root candidates, comparing paired-bootstrap regret and top-1 agreement against `hand` **at the same search depth**. Added `--threads` parallel root evaluation (deterministic output ordering).
  - New binary `sage-tournament`: 4-player seat-rotated BASE tournament where all 4 seats run fixed-depth Warlord expectimax with configurable leaves (`hand`, `broken`, `mlp:<path>`) and no deadline (`beam = 6`). Uses minimal rotational period (`period = 2` for symmetric 2v2 `[A, B, A, B]` → 200 distinct boards × 2 rotations = 400 distinct games with exact `[200, 200, 200, 200]` seat balance, preventing deterministic duplicate games).
- **Model**: reused existing `models/v1_from_rust.json` (no new models trained).

### 2. QBench v2 Dataset Build & CRN Verification (`data/qbench_v2_test.jsonl.gz`)

- **Pilot timing** (50 roots, `--menu full`, `M = 32`, 8 threads): 12.0 s wall (`8.64` candidates/root, `19/50` capped, `0.829 ms` wall/rollout) → projected ~18–23 min for 1,500 roots × `M = 128`, so full 1,500 roots ran with no reduction.
- **Full build** (`--split test --menu full --roots 1500 --rollouts 128 --threads 8 --seed 2026 --out data/qbench_v2_test.jsonl.gz`):
  - **Roots**: 1,500 independent roots (225 initial placement = 15.0%, 1,275 main game = 85.0%).
  - **Candidates**: 12,160 total (`8.1067`/root; 455 roots = 30.3% capped at 12, 1,045 roots = 69.7% kept the entire `warlord_prune` menu).
  - **Rollouts**: 1,556,480 CRN depth-1 Warlord rollouts, **0 truncations**.
  - **Wall time**: **15m 25s** (`925.1 s`: `10.0 s` root sampling + `911.9 s` rollouts; `0.586 ms` wall/rollout, ~`4.69` cpu-ms/rollout).
  - **CRN verification** across 53,016 candidate pairs: mean paired SE `0.02880` vs unpaired `0.03809`, RMS paired SE `0.03351` vs unpaired `0.04298`, **variance ratio `0.6081`** (39.2% variance reduction, 1.64× effective rollouts), SE ratio `0.7798`, mean within-pair correlation `+0.3780`.

### 3. G0b Ground-Truth Tournaments (4p 2v2, Fixed Depth 2, No Deadline, 400 Games Each)

Each match ran 400 games (`200` distinct boards × `2` rotations `[X, hand, X, hand]` and `[hand, X, hand, X]`, `seed = 91`, `beam = 6`, `0` truncations, exact `[200, 200, 200, 200]` seat balance per team):

| Matchup | Leaf X Wins | Leaf X Win Share (95% Wilson CI) | `hand` Win Share (95% Wilson CI) | X Wins by Seat `[0,1,2,3]` | Mean Turns | Wall Time (8t) |
|---|---:|---:|---:|---|---:|---:|
| `v1` vs `hand` | 96 / 400 | **24.0%** `[20.1%, 28.4%]` | 76.0% `[71.6%, 79.9%]` | `[27, 25, 21, 23]` | 82.67 | 4.82 s |
| `broken` vs `hand` | 112 / 400 | **28.0%** `[23.8%, 32.6%]` | 72.0% `[67.4%, 76.2%]` | `[31, 29, 28, 24]` | 87.39 | 5.27 s |

*(Symmetry check: reversing the field to `hand,broken,hand,broken` reproduced `broken` = 112/400 (`28.0%`, seats `[31, 29, 28, 24]`) identically. Both `v1` and `broken` are strongly and significantly worse than `hand` in actual fixed-depth-2 play, confirming G0's premise for both leaves.)*

### 4. QBench v2 Evaluation Metrics (1,500 Roots, 10,000 Paired Bootstrap Resamples)

#### Depth 2 (Primary Gate, Baseline = Depth-2 `hand`)

| Evaluator | Mean Regret | Δ Regret vs `hand` (95% CI) | Excludes 0? | Top-1 Agreement | Δ Top-1 vs `hand` (95% CI) | Disagrees w/ `hand` |
|---|---:|---:|:---:|---:|---:|---:|
| `hand` (d=2) | **0.05177** | 0.00000 (baseline) | — | **35.07%** | 0.00 pp (baseline) | 0.0% |
| `v1` (`mlp:models/v1_from_rust.json`, d=2) | **0.05226** | **+0.00048** `[-0.00204, +0.00311]` | **No** | **36.20%** | +1.13 pp `[-0.87, +3.20]` | 46.3% (695) |
| `broken` (d=2) | **0.05232** | **+0.00055** `[-0.00087, +0.00199]` | **No** | **35.13%** | +0.07 pp `[-1.40, +1.53]` | 26.5% (398) |
| `random` (exact uniform) | **0.06931** | **+0.01754** `[+0.01424, +0.02083]` | Yes (worse) | **27.60%** | -7.46 pp `[-9.46, -5.43]` | — |

- Depth-2 split breakdown (`Δ regret vs hand`):
  - **Initial placement (N = 225)**: `hand` `0.08830`; `v1` `+0.00826 [-0.00038, +0.01809]`; `broken` `-0.00042 [-0.00365, +0.00240]`; `random` `+0.05024 [+0.03570, +0.06544]`.
  - **Main game (N = 1,275)**: `hand` `0.04532`; `v1` `-0.00089 [-0.00341, +0.00169]`; `broken` `+0.00072 [-0.00090, +0.00230]`; `random` `+0.01177 [+0.00912, +0.01451]`.

#### Depth 3 (Baseline = Depth-3 `hand`)

| Evaluator | Mean Regret | Δ Regret vs `hand` (95% CI) | Excludes 0? | Top-1 Agreement | Δ Top-1 vs `hand` (95% CI) | Disagrees w/ `hand` |
|---|---:|---:|:---:|---:|---:|---:|
| `hand` (d=3) | **0.04863** | 0.00000 (baseline) | — | **36.40%** | 0.00 pp (baseline) | 0.0% |
| `v1` (`mlp:models/v1_from_rust.json`, d=3) | **0.04825** | **-0.00038** `[-0.00333, +0.00253]` | **No** | **38.20%** | +1.80 pp `[-0.27, +3.93]` | 47.3% (710) |
| `broken` (d=3) | **0.04970** | **+0.00107** `[-0.00046, +0.00263]` | **No** | **36.27%** | -0.13 pp `[-1.60, +1.33]` | 26.4% (396) |
| `random` (exact uniform) | **0.06931** | **+0.02068** `[+0.01725, +0.02419]` | Yes (worse) | **27.60%** | -8.80 pp `[-10.86, -6.69]` | — |

- Depth-3 split breakdown (`Δ regret vs hand`):
  - **Initial placement (N = 225)**: `hand` `0.08351`; `v1` `+0.00726 [-0.00378, +0.01854]`; `broken` `+0.00035 [-0.00299, +0.00340]`; `random` `+0.05503 [+0.04071, +0.07009]`.
  - **Main game (N = 1,275)**: `hand` `0.04248`; `v1` `-0.00173 [-0.00447, +0.00110]`; `broken` `+0.00119 [-0.00048, +0.00291]`; `random` `+0.01462 [+0.01180, +0.01756]`.

#### Depth 1 Reference (Baseline = Depth-1 `hand`)

| Evaluator | Mean Regret | Δ Regret vs `hand` (95% CI) | Excludes 0? | Top-1 Agreement | Disagrees w/ `hand` |
|---|---:|---:|:---:|---:|---:|
| `hand` (d=1) | 0.05645 | 0.00000 | — | 32.87% | 0.0% |
| `v1` (d=1) | 0.05644 | -0.00001 `[-0.00317, +0.00312]` | No | 33.40% | 53.1% (797) |
| `broken` (d=1) | 0.05659 | +0.00014 `[-0.00160, +0.00187]` | No | 32.87% | 30.5% (457) |
| `random` | 0.06931 | +0.01286 `[+0.00976, +0.01597]` | Yes (worse) | 27.60% | — |

*(Note: `hand` itself improves monotonically with depth on QBench v2 — regret `0.05645` at d=1 → `0.05177` at d=2 → `0.04863` at d=3 — confirming the search machinery works as intended.)*

### 5. Verbatim G0 v2 Gate Check & Diagnosis

Pre-registered rule (`docs/sage_plan.md`, Revision 2):
> **G0 v2 passes** iff, for every leaf X in {v1, broken-control}, the sign of QBench-v2 regret(X) - regret(hand) at depth 2 matches the sign of its tournament result vs hand, and both are significant. Otherwise QBench is not predictive and we stop and use small tournaments directly (now cheap in Rust).

| Leaf X | Tournament Win Share (d=2, 400g) | Tournament Significant? | QBench-v2 d=2 Δ Regret (95% CI) | QBench-v2 Significant? | Gate Condition |
|---|---:|:---:|---:|:---:|:---:|
| `v1` (`v1_from_rust.json`) | 24.0% `[20.1%, 28.4%]` (worse) | Yes | `+0.00048 [-0.00204, +0.00311]` | **No** | **FAIL** |
| `broken` (`city/settle_prog=0`) | 28.0% `[23.8%, 32.6%]` (worse) | Yes | `+0.00055 [-0.00087, +0.00199]` | **No** | **FAIL** |

**Why QBench v2 still fails to predict actual play:**
1. **Single-action dilution vs. full-game compounding**: QBench measures the win-probability impact of a *single* root action followed immediately by depth-1 `hand` rollouts on the very next action (often within the same turn) and across all remaining ~75 turns. A systematic leaf flaw (such as `broken` failing to save for cities/settlements, or `v1` chasing spurious trade/build evaluations) loses only ~0.0005–0.002 win probability on one isolated action — well below the Monte Carlo noise floor (`±0.0015–0.003`) even after 1.56M rollouts — yet compounds across ~75 decisions per game into a 24–28% vs 72–76% blowout.
2. **Rollout policy mismatch**: Continuing rollouts with depth-1 `hand` repairs the position immediately after a single blunder and rewards moves aligned with depth-1 `hand`'s own horizon quirks (notice `v1` actually scores slightly *lower* regret than `hand` on main-game roots at depth 2 and depth 3 despite losing 24–76 in play).
3. **Cost-effectiveness**: A 400-game fixed-depth-2 Rust tournament takes **~5 seconds** on 8 threads (~180× faster than the 15.5-minute QBench v2 dataset build) and separates both bad leaves from `hand` at >8σ. Per Revision 2, we retire QBench as a gate and use small Rust fixed-depth tournaments directly for evaluating Sage candidates.

### 6. Tests & Reproduction Commands

All workspace tests pass in release mode (`cargo test --workspace --release --manifest-path rust/Cargo.toml`), including 5 new tests:
- `catanatron_search::warlord::tests::warlord_search_with_leaf_matches_warlord_search_at_fixed_depth`
- `sage::qbench::tests::full_menu_keeps_top6_plus_6_distinct_random_when_gt_12`
- `sage::qbench::tests::full_menu_keeps_all_actions_when_le_12`
- `sage::qbench::tests::broken_warlord_value_zeroes_city_and_settlement_progress`
- `sage::qbench::tests::wilson_ci95_matches_known_values`

```bash
source $HOME/.cargo/env
cargo test --workspace --release --manifest-path rust/Cargo.toml
cargo build --release --manifest-path rust/Cargo.toml -p sage

# Task 1: QBench v2 full-menu dataset (1,500 roots, M=128)
./rust/target/release/qbench-build --split test --menu full --roots 1500 --rollouts 128 --threads 8 --seed 2026 --out data/qbench_v2_test.jsonl.gz

# Task 2: QBench v2 multi-ply evaluations (depths 2 and 3)
for d in 2 3 1; do
  for ev in hand mlp:models/v1_from_rust.json broken random; do
    ./rust/target/release/qbench-eval --data data/qbench_v2_test.jsonl.gz --evaluator "$ev" --search-depth "$d" --threads 8 --bench-leaf-ms 0
  done
done

# Task 3: G0b ground-truth tournaments (4p 2v2, depth 2, no deadline, 400 games each)
./rust/target/release/sage-tournament --field mlp:models/v1_from_rust.json,hand,mlp:models/v1_from_rust.json,hand --games 400 --depth 2 --threads 8 --seed 91
./rust/target/release/sage-tournament --field broken,hand,broken,hand --games 400 --depth 2 --threads 8 --seed 91
```
