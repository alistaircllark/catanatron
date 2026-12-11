# Rust Warlord Arena Benchmarks (Stdio Protocol)

Date: 2026-12-10  
Branch: `rust-warlord-arena` (branched from `custom-bots` at `fe19664`)  
Host: Apple M2 (8 cores: 4 performance + 4 efficiency), macOS (`aarch64-apple-darwin`), Rust release build (`cargo build --release`), CPython 3.12.16.

---

## 1. Setup

- **Rust stdio bot (`rust/crates/bot`)**: Added `--policy warlord` using `--budget-ms` (default `100`) plus optional `--beam` (default `6`) and `--max-depth` (default `6`), delegating to `catanatron_search::warlord_search` with unmodified `WARLORD_WEIGHTS`. Added unit tests covering argument parsing (`parses_warlord_options_with_defaults_and_overrides`) and fair snapshot import (`fair_dev_pool_ignores_leaked_deck_composition`, `fair_opponent_hands_conserve_bank_and_sizes`).
- **Arena registration (`scripts/arena.py`)**: Registered `RWARLORD` (`RWARLORD:<budget_ms>[:<beam>[:<max_depth>]]`) as a `StdioPlayer` subclass launching `rust/target/release/catanatron-bot --policy warlord ...` with `timeout_ms = max(2000, budget_ms * 10)`. Added `finally` cleanup in `run_game` so subprocess players close deterministically after each game.
- **No bot logic or weight changes**: Neither Python bot decision/value logic nor Rust Warlord weights were modified.
- **Benchmark harness**: All four arena runs used `scripts/arena.py` with `--games 200 --seed-start 1000 --workers 4` (pinned to M2's 4 performance cores to avoid efficiency-core timing skew or CPU oversubscription). 1v1 matchups play 100 seeds × 2 seat orders; 4p plays 50 seeds × 4 seat rotations. Confidence intervals are 95% Wald CIs (`1.96 * sqrt(p * (1 - p) / 200)`). All 800 games completed with **0 draws**, **0 timeouts**, and **0 protocol errors or forfeits**.

---

## 2. Information Fairness Audit & Mitigation

We audited the full stdio wire path across `catanatron/catanatron/players/stdio.py`, `catanatron/catanatron/protocol.py`, `catanatron/catanatron/serialization.py`, and `rust/crates/bot/src/import.rs`.

### What the Stdio Snapshot Exposes (`client_view`)

`StdioPlayer.decide` sends `decide_message(game, self.color)`, which passes `state_to_json(game)` through `client_view(doc, perspective=color)` (`SCHEMA_VERSION = 2`):

| Information | Exposed on Wire? | Notes |
|---|---|---|
| Game `seed` & `random_state` | **No** | Stripped by `client_view`. |
| Development-card deck **order** | **No** | Replaced by a `{card: count}` map (`Counter(development_listdeck)`). |
| Remaining dev-deck **per-card counts** | **Yes (Leak)** | `client_view` sends `Counter(state.development_listdeck)`, which excludes opponents' unplayed dev cards. Subtracting it from `STARTING_DEV_DECK - played - my_dev` leaks the exact aggregate multiset of opponents' unplayed dev cards (including hidden VPs) and reveals exact remaining-deck odds instead of the unseen-pool odds used by Python's fixed `execute_spectrum`. |
| Opponents' individual resource hands | **No** | `P{opp}_{RESOURCE}_IN_HAND` keys are popped; only `P{opp}_NUM_RESOURCES_IN_HAND` is sent alongside the public resource bank (`resource_freqdeck`). |
| Opponents' individual dev-card hands & `*_OWNED_AT_START` | **No** | Popped; only `P{opp}_NUM_DEVELOPMENT_CARDS_IN_HAND` is sent. |
| Opponents' hidden Victory Points (`ACTUAL_VICTORY_POINTS`) | **No** | Popped; only public `P{opp}_VICTORY_POINTS` is sent. |
| Private `action_records` (`BUY_DEVELOPMENT_CARD`, `MOVE_ROBBER`) | **Redacted** | Results for other seats are replaced with `null` (and `import.rs` ignores `action_records` altogether). |

### What Was Fixed in `rust/crates/bot/src/import.rs`

1. **Schema v2 & redacted opponent import**: Updated `import.rs` (previously written for unredacted `schema_version = 1`) to accept `schema_version` `1 | 2` and perspective-redacted opponent fields (`NUM_RESOURCES_IN_HAND`, `NUM_DEVELOPMENT_CARDS_IN_HAND`).
2. **Eliminating the `development_listdeck` composition leak (`import_fair_dev_pool`)**:
   - The Rust importer **completely ignores the per-card breakdown of `development_listdeck`**, reading only the scalar remaining deck size `D = sum(development_listdeck.values())` (and ignoring opponent per-card dev keys even if an unredacted snapshot were supplied).
   - It computes the true fair unseen pool strictly from public information and the bot's own hand:
     $$\text{unseen}[c] = \text{STARTING\_DEV\_DECK}[c] - \sum_{i} \text{PLAYED}_{i}[c] - \text{my\_dev}[c]$$
   - It splits `unseen` into `position.dev_bank` (summing to `D`, placing `VictoryPoint` cards in `dev_bank` first so opponents receive synthetic VPs only when unavoidable by pigeonhole, and only on opponents with `< 9` visible VPs to prevent spurious 10-VP enemy wins) and `position.players[opp].dev` (summing to each opponent's `NUM_DEVELOPMENT_CARDS_IN_HAND`).
   - Because `warlord_search` takes expectations over `dev_bank + sum(opp.dev) == unseen`, its `BUY_DEVELOPMENT_CARD` chance distribution is **identical** to Python's fixed `execute_spectrum` and completely invariant to the leaked per-card counts in `development_listdeck`.
3. **Public-only opponent resource reconstruction (`import_fair_opponent_hands`)**:
   - Computes the public aggregate opponent resource pool `opp_pool[r] = 19 - bank[r] - my_hand[r]` and apportions it proportionally (sequential largest-remainder) across opponents to match each opponent's public `NUM_RESOURCES_IN_HAND`.
   - In **1v1**, `opp_pool` uniquely determines the single opponent's hand from public bank arithmetic (matching Python `execute_spectrum`).
   - In **4-player** games, this preserves exact opponent hand sizes (for robber victim legality and 7-discards) and exact aggregate holdings (for `PLAY_MONOPOLY`), while giving the Rust bot **strictly less** per-opponent robber-steal information than in-process Python `WarlordPlayer` (which reads exact `get_player_freqdeck(game.state, robbed_color)` inside `execute_spectrum`).

---

## 3. Per-Decision Protocol Overhead

Measured single-threaded (zero CPU contention) using `catanatron-bot --metrics true`, comparing wall-clock time inside `StdioPlayer.decide()` against Rust's internal `warlord_search` duration (`result.stats.elapsed`):

| Workload | Games | Non-trivial Decisions | Startup + `hello` Mean (Median) | Wall / Move Mean (Median, p95) | Search / Move Mean (Median, p95) | Protocol Overhead (`wall - search`) Mean (Median, p95) | Depth 6 Completed | Budget-Capped (`depth < 6`) `wall - budget` Median (p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1v1 `RWARLORD:100` vs `WARLORD:0.1`** | 15 | 815 | 4.95 ms (4.04 ms) | 10.60 ms (1.25, 67.13 ms) | 10.01 ms (0.66, 66.64 ms) | **0.589 ms** (0.485, 0.869 ms) | 783 / 815 (96.1%) | 0.647 ms (0.983 ms) [n=32] |
| **1v1 `RWARLORD:20` vs `WARLORD:0.1`** | 15 | 825 | 6.89 ms (4.02 ms) | 5.88 ms (1.36, 20.72 ms) | 5.31 ms (0.78, 20.00 ms) | **0.567 ms** (0.496, 0.907 ms) | 693 / 825 (84.0%) | 0.623 ms (1.113 ms) [n=132] |
| **4p `RWARLORD:100` vs `W/O/EI:0.1`** | 10 | 483 | 4.17 ms (3.80 ms) | 20.82 ms (1.60, 101.01 ms) | 20.09 ms (0.69, 100.00 ms) | **0.734 ms** (0.698, 1.155 ms) | 420 / 483 (87.0%) | 0.940 ms (1.204 ms) [n=63] |

### Overhead Breakdown (Mean per Non-Trivial Decision)

| Component | 1v1 (`RWARLORD:100`, 7.4 KiB mean JSON) | 4p (`RWARLORD:100`, 12.0 KiB mean JSON) |
|---|---:|---:|
| Python `state_to_json` + `client_view` | 0.307 ms | 0.351 ms |
| Python `json.dumps` + pipe write | 0.087 ms | 0.131 ms |
| Rust `import::import` (incl. root action verification) | 0.055 ms | 0.069 ms |
| Rust JSON parse + pipe round-trip + Python `json.loads`/match | 0.140 ms | 0.183 ms |
| **Total protocol overhead (`wall - search`)** | **0.589 ms** | **0.734 ms** |

Protocol overhead is **~0.59 ms/move in 1v1** and **~0.73 ms/move in 4p** (< 0.8% of a 100 ms budget, ~2.8% of a 20 ms budget), dominated by Python-side `state_to_json` + `client_view` serialization (which walks `action_records` on each decision).

---

## 4. Arena Results (200 Seat-Balanced Games Each)

All new matchups ran on seeds `1000..` with 200 seat-swapped/rotated games and 0 draws. Reference Python-only numbers are from [docs/search_fix_rebenchmark.md](search_fix_rebenchmark.md) (same `--seed-start 1000`, 200 games, 0.1 s budgets).

### 1v1 Matchups

| Matchup (`scripts/arena.py` specs) | Win Rate (95% CI) | Record (W–L) | Avg VP (Left vs Right) | First-Seat Win Rate | Wall Time (4 workers) | Python-Only Reference (`search_fix_rebenchmark.md`) |
|---|---|---:|---:|---:|---:|---|
| **`RWARLORD:100` vs `WARLORD:0.1`** | **45.5% ± 6.9%** | 91–109 | 7.93 vs 8.15 | 54.5% | 146 s | — (same algorithm; 50% baseline) |
| **`RWARLORD:100` vs `F`** | **76.0% ± 5.9%** | 152–48 | 9.24 vs 6.29 | 56.0% | 36 s | `WARLORD:0.1` vs `F`: **74.5% ± 6.0%** (149–51, VP 9.12 vs 6.58) |
| **`RWARLORD:20` vs `WARLORD:0.1`** | **47.5% ± 6.9%** | 95–105 | 8.05 vs 8.06 | 54.5% | 140 s | — (5× lower Rust budget) |

### 4-Player Free-for-All (200 Games, Fair Share 25.0%)

Mixed 4p (`RWARLORD:100 WARLORD:0.1 OVERLORD:0.1 EI:0.1`, 392 s, 0 draws, first-seat win rate 25.0%) compared alongside the Python-only 4p FFA from `docs/search_fix_rebenchmark.md` (`WARLORD:0.1 OVERLORD:0.1 EI:0.1 SI:0.1`, 200 games, 0 draws, first-seat 27.5%):

| Player | Mixed 4p Win Rate (95% CI) | Mixed 4p Wins | Mixed 4p Avg VP | Python-Only 4p Win Rate (`search_fix_rebenchmark.md`) | Python-Only 4p Avg VP |
|---|---:|---:|---:|---:|---:|
| **`RWARLORD:100`** | **37.5% ± 6.7%** | 75 / 200 | 7.74 | — *(replaces `SI:0.1`: 17.5% ± 5.3%)* | — *(6.25)* |
| **`WARLORD:0.1`** | **43.0% ± 6.9%** | 86 / 200 | 7.89 | 54.5% ± 6.9% (109 / 200) | 8.78 |
| **`EI:0.1`** | **12.5% ± 4.6%** | 25 / 200 | 5.70 | 16.5% ± 5.1% (33 / 200) | 6.04 |
| **`OVERLORD:0.1`** | **7.0% ± 3.5%** | 14 / 200 | 5.67 | 11.5% ± 4.4% (23 / 200) | 6.20 |

Combined across both Warlord seats in the mixed 4p table, Warlord wins **161 / 200 (80.5%)** vs **39 / 200 (19.5%)** for `EI:0.1` + `OVERLORD:0.1`.

---

## 5. Analysis & Takeaways

1. **Strength parity with Python Warlord**:
   - Against `F`, `RWARLORD:100` wins **76.0% ± 5.9%** (152–48, avg VP 9.24 vs 6.29), statistically matching Python `WARLORD:0.1`'s **74.5% ± 6.0%** (149–51, avg VP 9.12 vs 6.58).
   - Head-to-head against Python `WARLORD:0.1` in 1v1, `RWARLORD:100` scores **45.5% ± 6.9%** (91–109) and `RWARLORD:20` scores **47.5% ± 6.9%** (95–105) — both well within the 95% CI of 50.0% parity.
   - In 4p FFA, `RWARLORD:100` (**37.5% ± 6.7%**) and `WARLORD:0.1` (**43.0% ± 6.9%**) both dominate `EI:0.1` (12.5%) and `OVERLORD:0.1` (7.0%), with overlapping 95% CIs between the two Warlords. Note that in 4p, in-process Python `WARLORD:0.1` retains exact opponent hand compositions on `MOVE_ROBBER` chance nodes, whereas `RWARLORD` over stdio operates strictly on redacted public hand sizes plus the aggregate bank pool.
2. **Time scaling saturates because of the own-turn `max_depth = 6` cap**:
   - Because Rust Warlord is ~78–193× faster per node than Python (`rust/docs/warlord-port.md`), even at a **20 ms** budget it already completes the full `max_depth = 6` search on **84.0%** of non-trivial 1v1 moves (mean 5.31 ms search time). Raising the budget 5× to **100 ms** only raises depth-6 completion from 84.0% to 96.1% (mean 10.01 ms search time) and produces no measurable win-rate gain (**47.5%** at 20 ms vs **45.5%** at 100 ms, within ±6.9% noise).
   - Meanwhile, after the `#408`/`#411` chance-node fixes made Python `WARLORD:0.1` 3.4× faster (median 45.9 ms/decision), Python Warlord also finishes depth 6 on a large fraction of moves, leaving limited room for raw speed alone to separate the two under identical own-turn depth-6 search. Unlocking Rust's ~100× speed advantage in playing strength will require search algorithms that actually use the extra budget (e.g., opponent-turn lookahead, wider beam / higher depth cap, or rollout/MCTS hybrids) rather than deeper own-turn depth-6 expectimax.

---

## 6. Reproduction Commands

```bash
# Build release Rust bot and run unit tests
source $HOME/.cargo/env
cargo test --workspace --release --manifest-path rust/Cargo.toml
cargo build --release --manifest-path rust/Cargo.toml -p catanatron-bot

# Run the four 200-game seat-balanced arena benchmarks
.venv/bin/python scripts/arena.py --players RWARLORD:100 WARLORD:0.1 --games 200 --seed-start 1000 --workers 4
.venv/bin/python scripts/arena.py --players RWARLORD:100 F --games 200 --seed-start 1000 --workers 4
.venv/bin/python scripts/arena.py --players RWARLORD:100 WARLORD:0.1 OVERLORD:0.1 EI:0.1 --games 200 --seed-start 1000 --workers 4
.venv/bin/python scripts/arena.py --players RWARLORD:20 WARLORD:0.1 --games 200 --seed-start 1000 --workers 4
```
