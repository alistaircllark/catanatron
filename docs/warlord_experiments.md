# WarlordPlayer: design and experiment log (Nov 2026)

`WarlordPlayer` (`catanatron/catanatron/players/warlord.py`, CLI code `WL`) is a
new bot written to beat the earlier LLM-written bots in this fork
(SmartIterative `SI`, EliteIterative `EI`, Overlord, HeuristicMCTS, Expansionist)
without modifying them.

## Design

* **Own-turn expectimax.** Search plans only our own turn (builds, trades,
  dev cards, and the roll when we decide before rolling). Dice, dev-card draws
  and robber steals are true expectations; there are no min nodes, so no
  alpha-beta window corrupts the expectations (a bug in SI/EI/Overlord).
* **Iterative deepening** under a time budget, beam of 6 at inner nodes, root
  re-ordered after each completed depth. Depth 1 always completes, so it never
  falls back to a random move.
* **Plan-aware hand value.** Cards count towards a city / settlement / road /
  dev card only if that build is possible, weighted *above* road reachability.
  Catanatron's stock "contender" weights value a hand at ~1e2 vs ~1e4 for road
  reachability, so deeper search learns to trade away a near-complete city to
  lay a road. That is why deeper-search contender bots lose to one-ply greedy
  play (`F`), and why fixing it was the single biggest gain.
* **Leader-targeting opponent term**: every opponent's production is penalised,
  weighted by their visible VPs.
* **Robber pruning over all opponents** (`warlord_prune`). The shared
  `list_prunned_actions` keeps one robber move aimed at the *first opponent in
  seat order*; Warlord keeps every move that blocks an opponent and not itself.

## Results (final code, 24 Nov 2026)

1v1, seat-swapped seeds, equal 0.1 s budgets, 200 games each (±~6 pp 95% CI):

| Opponent | Warlord win rate |
|---|---|
| ValueFunction `F` | 72.0% |
| EliteIterative `EI` | 75.5% |
| SmartIterative `SI` | 78.5% |
| Overlord | 74.5% |
| AlphaBeta depth 2 (contender, pruning) | 79.5% |
| Expansionist / HeuristicMCTS:25 (40 games) | 100% |

4-player free-for-all (Warlord, Overlord, EI, SI), 0.1 s, 200 games:
**Warlord 56.0%**, Overlord 14.5%, EI 16.0%, SI 13.5% (fair share 25%).

**Default budgets** (each bot's own default: Warlord 1.5 s, Overlord/EI 1.9 s, SI 1.5 s):

| Matchup | Games | Warlord |
|---|---|---|
| 1v1 vs Overlord:1.9 | 184 | 77.7% (143-41; a first 24-game sample went 24-0) |
| 1v1 vs EliteIterative:1.9 | 120 | 77.5% (93-27) |
| 1v1 vs SmartIterative:1.5 | 48 | 89.6% (43-5) |
| 4p FFA (Warlord, Overlord, EI, SI) | 80 | 52.5% (Overlord 18.8%, EI 13.8%, SI 15.0%) |

4-player robustness check against a different table (Warlord, `F`, AlphaBeta
depth 2, EI), 0.1 s, 200 games: **Warlord 55.0%**, F 12.0%, AB 17.0%, EI 16.0%.

For calibration, the old bots also lose to plain greedy `F` at equal budget
(EI 33%, Overlord 42.5% over 120 games).

## What helped

| Change | Evidence |
|---|---|
| Plan-aware hand value | depth-6 Warlord vs `F`: 27% → 54% |
| Dev cards in hand valued at 3e4 (were ~11) | vs `F`: ~52% → ~59% |
| City/settlement progress doubled (6e4 / 4e4) | vs `F`: 55% → 61% |
| All-opponent robber pruning | 4p (Warlord, v1, F, EI): Warlord 45.0% vs v1 30.5% |
| Last-ply de-duplication in search | efficiency only (same values) |

## What did not help (negative results, kept for the record)

* **Greedy one-weight tuner** (`scripts/tune_warlord.py`, 32 candidates x 300
  games, accept > 55.5%): nothing accepted; weights are at a local optimum.
  Clearly harmful: `longest_road` 1e4 (37%), `city_progress` 1.2e5 (39%),
  removing `variety` (42%), larger discard penalty (43-48%).
* **Port value terms** (2:1 matched production, 3:1): 46-50%.
* **Learned value function** (`warlord_features.py`, `gen_value_data.py`,
  `train_value.py`): an MLP on 214k positions from 6,000 mixed-bot games
  predicts the winner well (val log-loss 0.38 vs 0.63 prior, 81% acc) but is a
  poor *move-ranking* signal inside search: 30-34% as the leaf value, 36-39%
  as a small residual on the hand value, 51% for initial placement only. The
  data is off-policy (weak bots' habits become features) and outcome
  regression does not isolate within-turn action effects. A future attempt
  should use on-policy Warlord self-play and search-based targets.
* **Robber steals weighted by victim hand** instead of uniform: neutral.
* **Search shape**: depth cap 2 ≈ depth 6 at 0.05 s (51.7%), beam 3/12 ≈ 6;
  depth 1 is much worse (25%). Search matters, but only the first two plies.
* **More time**: Warlord at 0.3 s vs itself at 0.05 s: 50.5% (200 games).
  Strength is saturated at ~0.05 s/move, so `TIME_BUDGET_SECS` can be set low
  for fast simulations, and further gains must come from the value function.
  Warlord at 0.05 s still beats EliteIterative at its full 1.9 s: 80.0% (32-8,
  40 games), i.e. with ~38x less thinking time; and beats Overlord at 1.9 s
  72.0% (144-56, 200 games).
* `reachable_production_0` = 1e4 re-tested over 600 games: 49.7% (the earlier
  53% was noise).

## Tooling

* `scripts/arena.py` - parallel, seat-rotated arena with 95% CIs.
  `python scripts/arena.py --players WARLORD:0.1 OVERLORD:0.1 --games 200`
* `scripts/tune_warlord.py` - greedy weight tuner / candidate tester.
* `scripts/gen_value_data.py`, `scripts/train_value.py` - learned value pipeline
  (needs numpy + torch; inference in the bot is pure Python).
