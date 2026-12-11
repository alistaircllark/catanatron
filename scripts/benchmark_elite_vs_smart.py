#!/usr/bin/env python

import argparse
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "catanatron"))

from catanatron.game import Game
from catanatron.models.map import build_map
from catanatron.models.player import Color
from catanatron.players.elite_iterative import EliteIterativePlayer
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.players.smart_iterative import SmartIterativePlayer


@dataclass
class MatchResult:
    game_number: int
    seed: int
    swapped_colors: bool
    winner: str
    elite_color: Color
    elite_seat: int
    opponent_seat: int
    turns: int
    duration_secs: float


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run reproducible mirrored head-to-head matches between "
            "EliteIterativePlayer and a selected opponent."
        )
    )
    parser.add_argument("--games", type=int, default=12, help="Total games to run.")
    parser.add_argument(
        "--seed-start",
        type=int,
        default=10_000,
        help="Starting seed. Adjacent mirrored games reuse the same seed.",
    )
    parser.add_argument(
        "--opponent",
        choices=["smart", "alphabeta"],
        default="smart",
        help="Opponent to benchmark against.",
    )
    parser.add_argument(
        "--elite-time-budget",
        type=float,
        default=1.9,
        help="Per-move time budget for EliteIterativePlayer.",
    )
    parser.add_argument(
        "--elite-root-order-threshold",
        type=int,
        default=2,
        help="Minimum action count before EliteIterativePlayer does root reordering.",
    )
    parser.add_argument(
        "--smart-time-budget",
        type=float,
        default=1.5,
        help="Per-move time budget for SmartIterativePlayer when --opponent smart.",
    )
    parser.add_argument(
        "--alphabeta-depth",
        type=int,
        default=2,
        help="Search depth for AlphaBetaPlayer when --opponent alphabeta.",
    )
    parser.add_argument(
        "--alphabeta-pruning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable alpha-beta pruning for AlphaBetaPlayer.",
    )
    parser.add_argument(
        "--alphabeta-value-fn",
        choices=["base", "contender"],
        default="contender",
        help="Value function used by AlphaBetaPlayer when --opponent alphabeta.",
    )
    parser.add_argument(
        "--map",
        choices=["BASE", "MINI", "TOURNAMENT"],
        default="BASE",
        help="Map type.",
    )
    parser.add_argument(
        "--number-placement",
        choices=["official_spiral", "random"],
        default="official_spiral",
        help="Number token placement mode.",
    )
    parser.add_argument(
        "--vps-to-win",
        type=int,
        default=10,
        help="Victory points needed to win.",
    )
    parser.add_argument(
        "--friendly-robber",
        action="store_true",
        help="Enable friendly robber mode.",
    )
    return parser.parse_args()


def build_opponent(color: Color, args):
    if args.opponent == "smart":
        return SmartIterativePlayer(color, args.smart_time_budget)

    value_fn_builder_name = "C" if args.alphabeta_value_fn == "contender" else None
    return AlphaBetaPlayer(
        color,
        args.alphabeta_depth,
        args.alphabeta_pruning,
        value_fn_builder_name,
    )


def build_players(swapped_colors: bool, args):
    elite_kwargs = {
        "time_budget_secs": args.elite_time_budget,
        "root_order_threshold": args.elite_root_order_threshold,
    }
    if swapped_colors:
        colors = {"opponent": Color.RED, "elite": Color.BLUE}
        players = [
            build_opponent(colors["opponent"], args),
            EliteIterativePlayer(colors["elite"], **elite_kwargs),
        ]
    else:
        colors = {"elite": Color.RED, "opponent": Color.BLUE}
        players = [
            EliteIterativePlayer(colors["elite"], **elite_kwargs),
            build_opponent(colors["opponent"], args),
        ]
    return players, colors


def run_match(game_number: int, seed: int, swapped_colors: bool, args) -> MatchResult:
    players, colors = build_players(swapped_colors, args)

    random.seed(seed)
    catan_map = build_map(args.map, args.number_placement)

    start = time.time()
    game = Game(
        players,
        seed=seed,
        friendly_robber=args.friendly_robber,
        vps_to_win=args.vps_to_win,
        catan_map=catan_map,
    )
    winner_color = game.play()
    duration_secs = time.time() - start

    winner = "draw"
    for label, color in colors.items():
        if color == winner_color:
            winner = label
            break

    return MatchResult(
        game_number=game_number,
        seed=seed,
        swapped_colors=swapped_colors,
        winner=winner,
        elite_color=colors["elite"],
        elite_seat=game.state.colors.index(colors["elite"]),
        opponent_seat=game.state.colors.index(colors["opponent"]),
        turns=game.state.num_turns,
        duration_secs=duration_secs,
    )


def print_match(result: MatchResult, opponent_label: str):
    print(
        "game={game:03d} seed={seed} swapped={swapped} winner={winner:<9} "
        "elite_color={elite_color:<6} elite_seat={elite_seat} {opponent_label}_seat={opponent_seat} "
        "turns={turns:>3} duration={duration:.2f}s".format(
            game=result.game_number,
            seed=result.seed,
            swapped=int(result.swapped_colors),
            winner=result.winner,
            elite_color=result.elite_color.value,
            elite_seat=result.elite_seat,
            opponent_label=opponent_label,
            opponent_seat=result.opponent_seat,
            turns=result.turns,
            duration=result.duration_secs,
        )
    )


def summarize(results, opponent_label: str):
    elite_wins = sum(result.winner == "elite" for result in results)
    opponent_wins = sum(result.winner == "opponent" for result in results)
    draws = sum(result.winner == "draw" for result in results)

    elite_games_as_first = [result for result in results if result.elite_seat == 0]
    elite_games_as_second = [result for result in results if result.elite_seat == 1]

    def win_rate(filtered_results):
        if not filtered_results:
            return 0.0
        wins = sum(result.winner == "elite" for result in filtered_results)
        return wins / len(filtered_results)

    print()
    print("Summary")
    print(f"opponent={opponent_label}")
    print(f"total_games={len(results)}")
    print(f"elite_wins={elite_wins}")
    print(f"{opponent_label}_wins={opponent_wins}")
    print(f"draws={draws}")
    print(f"elite_win_rate={elite_wins / len(results):.3f}")
    print(f"elite_win_rate_as_first={win_rate(elite_games_as_first):.3f}")
    print(f"elite_win_rate_as_second={win_rate(elite_games_as_second):.3f}")
    print(f"average_turns={mean(result.turns for result in results):.2f}")
    print(f"average_duration_secs={mean(result.duration_secs for result in results):.2f}")
    print(f"seed_range={results[0].seed}..{results[-1].seed}")


def main():
    args = parse_args()
    if args.map == "TOURNAMENT" and args.number_placement == "official_spiral":
        raise SystemExit(
            "TOURNAMENT maps require --number-placement random in this benchmark."
        )

    results = []

    for game_number in range(args.games):
        seed = args.seed_start + (game_number // 2)
        swapped_colors = bool(game_number % 2)
        result = run_match(game_number + 1, seed, swapped_colors, args)
        results.append(result)
        print_match(result, args.opponent)

    summarize(results, args.opponent)


if __name__ == "__main__":
    main()
