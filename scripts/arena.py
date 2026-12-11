#!/usr/bin/env python
"""Parallel, seat-balanced arena for comparing Catan bots.

Examples:
    # 1v1, each seed played twice with seats swapped
    python scripts/arena.py --players WARLORD:0.3 EI:0.3 --games 40

    # 4-player free-for-all, seats rotated across every seed
    python scripts/arena.py --players WARLORD:0.3 EI:0.3 SI:0.3 OVERLORD:0.3 --games 40

Player spec: NAME[:arg1[:arg2...]] where NAME is a key of PLAYER_FACTORIES.
Args are passed positionally to the player constructor after the color.
"""
import argparse
import multiprocessing as mp
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "catanatron"))

from catanatron.game import Game  # noqa: E402
from catanatron.models.player import Color, Player, RandomPlayer  # noqa: E402
from catanatron.params import build_params  # noqa: E402
from catanatron.registry import parse_spec  # noqa: E402
from catanatron.state_functions import get_actual_victory_points  # noqa: E402

COLORS = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]


def _factories():
    from catanatron.players.weighted_random import WeightedRandomPlayer
    from catanatron.players.value import ValueFunctionPlayer
    from catanatron.players.minimax import AlphaBetaPlayer
    from catanatron.players.smart_iterative import SmartIterativePlayer
    from catanatron.players.elite_iterative import EliteIterativePlayer
    from catanatron.players.overlord import OverlordPlayer
    from catanatron.players.expansionist import EconomicExpansionistPlayer
    from catanatron.players.heuristic_mcts import HeuristicMCTSPlayer
    from catanatron.players.warlord import WarlordPlayer, WarlordNetPlayer, warlord_value_fn

    from catanatron.players.tree_search_utils import list_prunned_actions

    class WarlordV1(WarlordPlayer):
        """Frozen baseline: shared pruner (robber aimed at first opponent only)."""

        def _prune(self, game):
            return list_prunned_actions(game)

    import json, os

    class WarlordTuneA(WarlordPlayer):
        """Warlord with weight overrides from $WT_A (JSON); used by tune_warlord.py."""

        def __init__(self, color, *args):
            super().__init__(color, *args)
            self.value_fn = warlord_value_fn(json.loads(os.environ.get("WT_A", "{}")))

    class WarlordTuneB(WarlordPlayer):
        def __init__(self, color, *args):
            super().__init__(color, *args)
            self.value_fn = warlord_value_fn(json.loads(os.environ.get("WT_B", "{}")))

    from catanatron.players.warlord import LearnedValue

    class WarlordLearnedSetup(WarlordPlayer):
        """Experimental: learned value only during initial placement. Args: budget, model_path."""

        def __init__(self, color, budget=1.5, model_path=None):
            super().__init__(color, budget)
            learned = LearnedValue(model_path) if model_path else LearnedValue()
            hand = self.value_fn
            self.value_fn = lambda g, c: learned(g, c) if g.state.is_initial_build_phase else hand(g, c)

    class WarlordResidual(WarlordPlayer):
        """Experimental: hand value + K * learned logit. Args: budget, K, model_path."""

        def __init__(self, color, budget=1.5, k=1e7, model_path=None):
            super().__init__(color, budget)
            learned = LearnedValue(model_path) if model_path else LearnedValue()
            hand = self.value_fn
            k = float(k)
            self.value_fn = lambda g, c: hand(g, c) + (k * learned.logit(g, c) if g.winning_color() is None else 0.0)

    from catanatron.players.stdio import StdioPlayer

    rust_bot_bin = REPO_ROOT / "rust" / "target" / "release" / "catanatron-bot"

    class RustWarlordPlayer(StdioPlayer):
        """Rust Warlord over the stdio protocol. Args: budget_ms (100), beam (6), max_depth (6)."""

        def __init__(self, color, budget_ms=100, beam=6, max_depth=6, timeout_ms=None):
            budget_ms = int(budget_ms)
            beam = int(beam)
            max_depth = int(max_depth)
            if not rust_bot_bin.is_file():
                raise FileNotFoundError(
                    f"Rust bot binary not found at {rust_bot_bin}; build it with "
                    "`cargo build --release --manifest-path rust/Cargo.toml -p catanatron-bot`"
                )
            if timeout_ms is None:
                timeout_ms = max(2000, budget_ms * 10)
            self.COMMAND = [
                str(rust_bot_bin),
                "--policy",
                "warlord",
                "--budget-ms",
                str(budget_ms),
                "--beam",
                str(beam),
                "--max-depth",
                str(max_depth),
            ]
            super().__init__(color, StdioPlayer.Params(timeout_ms=int(timeout_ms)))

    return {
        "WRES": WarlordResidual,
        "WLS": WarlordLearnedSetup,
        "WTA": WarlordTuneA,
        "WTB": WarlordTuneB,
        "WV1": WarlordV1,
        "R": RandomPlayer,
        "W": WeightedRandomPlayer,
        "F": ValueFunctionPlayer,
        "AB": AlphaBetaPlayer,
        "SI": SmartIterativePlayer,
        "EI": EliteIterativePlayer,
        "OVERLORD": OverlordPlayer,
        "EXP": EconomicExpansionistPlayer,
        "HMCTS": HeuristicMCTSPlayer,
        "WARLORD": WarlordPlayer,
        "WNET": WarlordNetPlayer,
        "RWARLORD": RustWarlordPlayer,
    }


def build_player(spec, color):
    name, args, named = parse_spec(spec)
    cls = _factories()[name]
    if named or cls.__init__ is Player.__init__:
        return cls(color, build_params(cls, args, named))
    return cls(color, *args)


def run_game(job):
    seed, specs, seat_order = job
    # seat_order[i] = index into specs that sits in seat i
    seated_specs = [specs[i] for i in seat_order]
    players = [build_player(s, COLORS[seat]) for seat, s in enumerate(seated_specs)]
    try:
        start = time.time()
        game = Game(players, seed=seed)
        winner = game.play()
        color_to_spec_idx = {COLORS[seat]: seat_order[seat] for seat in range(len(specs))}
        vps = {
            color_to_spec_idx[c]: get_actual_victory_points(game.state, c)
            for c in game.state.colors
        }
        return {
            "seed": seed,
            "winner": None if winner is None else color_to_spec_idx[winner],
            "first_seat_spec": seat_order[0],
            "vps": vps,
            "turns": game.state.num_turns,
            "secs": time.time() - start,
        }
    finally:
        for player in players:
            if hasattr(player, "close"):
                player.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--players", nargs="+", required=True)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = parser.parse_args()

    specs = args.players
    n = len(specs)
    jobs = []
    seed = args.seed_start
    while len(jobs) < args.games:
        # rotate seats so every spec gets every seat for the same board
        for r in range(n):
            if len(jobs) >= args.games:
                break
            jobs.append((seed, specs, [(i + r) % n for i in range(n)]))
        seed += 1

    wins = Counter()
    vp_sum = defaultdict(float)
    first_seat_wins = 0
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_game, jobs), 1):
            wins[res["winner"]] += 1
            for k, v in res["vps"].items():
                vp_sum[k] += v
            if res["winner"] == res["first_seat_spec"]:
                first_seat_wins += 1
            if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
                summary = " ".join(f"{specs[k]}={wins[k]}" for k in range(n))
                print(f"[{i}/{len(jobs)}] {summary} draws={wins[None]} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    total = len(jobs)
    print("\nResults")
    for k in range(n):
        p = wins[k] / total
        ci = 1.96 * (p * (1 - p) / total) ** 0.5
        print(f"  {specs[k]:<20} wins {wins[k]:>4} ({p:6.1%} ±{ci:5.1%})"
              f"  avg VP {vp_sum[k] / total:5.2f}")
    print(f"  draws/turn-limit     {wins[None]}")
    print(f"  first-seat win rate  {first_seat_wins / total:.1%}")


if __name__ == "__main__":
    main()
