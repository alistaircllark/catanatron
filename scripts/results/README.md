# Warlord experiment log (2026-11-24)

All results are from `scripts/arena.py` at an equal time budget per move, with seats rotated on the same seeds. ± is a 95% confidence interval.

## Final Warlord (default weights, beam 6, depth 6, multi-opponent robber pruning)

| Matchup | Result |
|---|---|
| 1v1 vs EliteIterative (0.1s / 0.5s) | 71% / 77% |
| 1v1 vs SmartIterative 0.1s | 76% |
| 1v1 vs Overlord (0.1s / 0.5s) | 61% / 62.5% |
| 1v1 vs AlphaBeta depth 2 | 76% |
| 1v1 vs ValueFunction (F) | ~57% |
| 4-player vs Overlord, Elite, Smart (200 games) | Warlord 49% (fair share is 25%), Overlord 18%, Elite 17%, Smart 16% |
| 4-player robber fix: new vs v1 (with F and Elite) | 45% vs 30.5% |

## Experiments that did not help

- **Learned value MLP** (214k positions, validation loss 0.38): it predicts the winner well, but loses 30–34% to hand-tuned Warlord when used inside the search.
- **Greedy weight tuning** (`tune_r1.jsonl`): 32 single-weight changes at 300 games each, and none beat the current weights.
- **Search settings** (`search_sweep.txt`, `beam10_confirm.txt`): beam 3 or 10, depth 3 or 10, and a 0.3s budget are all within noise of the defaults. Beam 10 scored 49.5% over 400 games.

## Suggested next steps

- Train the value model on data from Warlord playing itself, with search-based targets, instead of game outcomes from a mixed bot pool.
- Model opponents' replies, which matters for blocking and initial placement.
- Port the engine to Rust for more simulation throughput.

## Learned value v2 (Warlord self-play only, 5,000 games, 183k positions)

- The MLP reached validation loss 0.46 (prior-only baseline: 0.62). Results against hand-tuned Warlord over 200 games each:

| How the model is used | Win rate vs Warlord |
|---|---|
| Learned value alone | 31.5% |
| Hand value, plus learned value as a tie-breaker at 1e7 per logit | 43.0% |
| Hand value, plus learned value as a tie-breaker at 1e5 per logit | 49.0% (no effect) |

- Conclusion: a value model trained on game outcomes doesn't help this search, even with self-play data. The next attempt should use search-based targets, such as TD(λ) on search values or distilling deeper-search Q-values, rather than final game results.

## At default budgets (Warlord 1.5s per move vs opponents at their default 1.9s), 32 games each

| Matchup | Warlord win rate |
|---|---|
| vs Overlord | 90.6% (29–3); second batch 68.8% (22–10); combined 51–13 = 79.7% over 64 games |
| vs EliteIterative | 87.5% (28–4); second batch 78.1% (25–7); combined 53–11 = 82.8% over 64 games |

- Warlord's lead grows with more thinking time. The old bots' alpha-beta-based search gains little from deeper search.

## 4-player free-for-all at default budgets (160 games, all seats rotated)

| Player | Win rate | ± (95% CI) |
|---|---|---|
| Warlord 1.5s | 55.0% (88/160) | ±7.7% |
| SmartIterative 1.5s | 19.4% | |
| Overlord 1.9s | 13.8% | |
| EliteIterative 1.9s | 11.9% | |

An even share would be 25% each.

## More 1v1 at default budgets (32 games each)

| Matchup | Warlord win rate |
|---|---|
| vs SmartIterative 1.5s | 81.2% (26–6) |
| vs AlphaBeta depth 2 (contender) | 65.6% (21–11) |
| vs AlphaBeta depth 2, second batch (48 games) | 83.3% (40–8); combined 61–19 = 76% over 80 games |
