#!/usr/bin/env python3
"""Export ~500 varied Python game positions with Warlord value-function ground truth.

Reuses the canonical `FixtureState` snapshot schema from `export_fixtures.py` and
records `warlord_value_fn()(game, color)` (plus per-term breakdown) for every seat.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from export_fixtures import normalize, trade_responded  # noqa: E402

from catanatron.features import reachability_features  # noqa: E402
from catanatron.game import Game  # noqa: E402
from catanatron.models.enums import (  # noqa: E402
    ActionPrompt,
    CITY,
    DEVELOPMENT_CARDS,
    RESOURCES,
    SETTLEMENT,
)
from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS, build_map  # noqa: E402
from catanatron.models.player import Color, RandomPlayer  # noqa: E402
from catanatron.players.weighted_random import WeightedRandomPlayer  # noqa: E402
from catanatron.players.warlord import (  # noqa: E402
    WARLORD_WEIGHTS,
    WIN_VALUE,
    _production_by_resource,
    warlord_value_fn,
)
from catanatron.state_functions import (  # noqa: E402
    get_longest_road_length,
    get_played_dev_cards,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)

ROOT = TOOLS_DIR.parent
DEFAULT_OUT = ROOT / "tests" / "fixtures" / "warlord-value-parity.jsonl"


def python_warlord_terms(game: Game, color: Color) -> dict[str, Any]:
    """Compute the exact weighted terms matching `warlord_value_fn` for diagnostics."""
    params = WARLORD_WEIGHTS
    state = game.state
    winner = game.winning_color()
    if winner is not None:
        total = float(WIN_VALUE if winner == color else -WIN_VALUE)
        return {
            "terminal": True,
            "vps": 0.0,
            "enemy_max_vps": 0.0,
            "production": 0.0,
            "variety": 0.0,
            "enemy_production": 0.0,
            "reachable_production_0": 0.0,
            "reachable_production_1": 0.0,
            "buildable_nodes": 0.0,
            "num_tiles": 0.0,
            "hand_synergy": 0.0,
            "plan_value": 0.0,
            "hand_resources": 0.0,
            "discard_penalty": 0.0,
            "longest_road": 0.0,
            "hand_devs": 0.0,
            "army_size": 0.0,
            "total": total,
        }

    board = state.board
    robber_tile = board.map.tiles[board.robber_coordinate]
    key = player_key(state, color)
    ps = state.player_state

    prod = _production_by_resource(state, color, robber_tile)
    production = sum(prod.values())
    variety = sum(1 for v in prod.values() if v > 0)

    enemy_production = 0.0
    enemy_max_vps = 0
    enemies = [c for c in state.colors if c != color]
    for enemy in enemies:
        ekey = player_key(state, enemy)
        evps = ps[f"{ekey}_VICTORY_POINTS"]
        enemy_max_vps = max(enemy_max_vps, evps)
        eprod = sum(_production_by_resource(state, enemy, robber_tile).values())
        enemy_production += eprod * (1 + params["enemy_threat_slope"] * evps)
    enemy_production /= max(1, len(enemies))

    reach = reachability_features(game, color, 2)
    reach0 = sum(reach[f"P0_0_ROAD_REACHABLE_{r}"] for r in RESOURCES)
    reach1 = sum(reach[f"P0_1_ROAD_REACHABLE_{r}"] for r in RESOURCES)
    num_buildable = len(board.buildable_node_ids(color))

    owned_tiles = set()
    buildings = state.buildings_by_color[color]
    for n in buildings[SETTLEMENT] + buildings[CITY]:
        owned_tiles.update(board.map.adjacent_tiles[n])

    wheat = ps[f"{key}_WHEAT_IN_HAND"]
    ore = ps[f"{key}_ORE_IN_HAND"]
    sheep = ps[f"{key}_SHEEP_IN_HAND"]
    brick = ps[f"{key}_BRICK_IN_HAND"]
    wood = ps[f"{key}_WOOD_IN_HAND"]
    distance_to_city = (max(2 - wheat, 0) + max(3 - ore, 0)) / 5.0
    distance_to_settlement = (
        max(1 - wheat, 0)
        + max(1 - sheep, 0)
        + max(1 - brick, 0)
        + max(1 - wood, 0)
    ) / 4.0
    hand_synergy = (2 - distance_to_city - distance_to_settlement) / 2

    can_city = len(buildings[SETTLEMENT]) > 0 and ps[f"{key}_CITIES_AVAILABLE"] > 0
    can_settle = num_buildable > 0 and ps[f"{key}_SETTLEMENTS_AVAILABLE"] > 0
    plan_value = 0.0
    if can_city:
        plan_value += params["city_progress"] * (min(wheat, 2) + min(ore, 3)) / 5.0
    if can_settle:
        plan_value += (
            params["settlement_progress"]
            * (min(wheat, 1) + min(sheep, 1) + min(brick, 1) + min(wood, 1))
            / 4.0
        )
    elif ps[f"{key}_ROADS_AVAILABLE"] > 0:
        plan_value += params["road_progress"] * (min(wood, 1) + min(brick, 1)) / 2.0
    plan_value += (
        params["dev_progress"] * (min(ore, 1) + min(wheat, 1) + min(sheep, 1)) / 3.0
    )
    num_in_hand = player_num_resource_cards(state, color)
    discard_penalty = float(params["discard_penalty"] if num_in_hand > 7 else 0)

    vp_field = (
        "ACTUAL_VICTORY_POINTS" if params["count_hidden_vps"] else "VICTORY_POINTS"
    )
    longest_road_factor = params["longest_road"] if num_buildable == 0 else 0.1

    t_vps = float(ps[f"{key}_{vp_field}"] * params["vps"])
    t_enemy_max_vps = float(enemy_max_vps * params["enemy_max_vps"])
    t_production = float(production * params["production"])
    t_variety = float(variety * params["variety"])
    t_enemy_production = float(enemy_production * params["enemy_production"])
    t_reach0 = float(reach0 * params["reachable_production_0"])
    t_reach1 = float(reach1 * params["reachable_production_1"])
    t_buildable = float(num_buildable * params["buildable_nodes"])
    t_num_tiles = float(len(owned_tiles) * params["num_tiles"])
    t_hand_synergy = float(hand_synergy * params["hand_synergy"])
    t_plan_value = float(plan_value)
    t_hand_resources = float(num_in_hand * params["hand_resources"])
    t_discard = float(discard_penalty)
    t_longest_road = float(get_longest_road_length(state, color) * longest_road_factor)
    t_hand_devs = float(player_num_dev_cards(state, color) * params["hand_devs"])
    t_army_size = float(get_played_dev_cards(state, color, "KNIGHT") * params["army_size"])

    total = float(
        t_vps
        + t_enemy_max_vps
        + t_production
        + t_variety
        + t_enemy_production
        + t_reach0
        + t_reach1
        + t_buildable
        + t_num_tiles
        + t_hand_synergy
        + t_plan_value
        + t_hand_resources
        + t_discard
        + t_longest_road
        + t_hand_devs
        + t_army_size
    )
    return {
        "terminal": False,
        "vps": t_vps,
        "enemy_max_vps": t_enemy_max_vps,
        "production": t_production,
        "variety": t_variety,
        "enemy_production": t_enemy_production,
        "reachable_production_0": t_reach0,
        "reachable_production_1": t_reach1,
        "buildable_nodes": t_buildable,
        "num_tiles": t_num_tiles,
        "hand_synergy": t_hand_synergy,
        "plan_value": t_plan_value,
        "hand_resources": t_hand_resources,
        "discard_penalty": t_discard,
        "longest_road": t_longest_road,
        "hand_devs": t_hand_devs,
        "army_size": t_army_size,
        "total": total,
    }


def discard_counts_compat(state) -> list[int]:
    if hasattr(state, "discard_counts"):
        return list(state.discard_counts)
    if not state.is_discarding:
        return [0] * len(state.colors)
    counts = []
    for index, color in enumerate(state.colors):
        if index < state.current_player_index:
            counts.append(0)
        else:
            hand = player_num_resource_cards(state, color)
            counts.append(hand // 2 if hand > state.discard_limit else 0)
    return counts


def phase_value_compat(game: Game, discard_counts: list[int]) -> dict[str, Any]:
    state = game.state
    actor = state.current_color().value
    winner = game.winning_color()
    if winner is not None:
        return {"kind": "TERMINAL", "winner": winner.value}
    turn_prefix = f"P{state.current_turn_index}_"
    resume_post_roll = state.player_state[turn_prefix + "HAS_ROLLED"]
    if state.is_initial_build_phase:
        kind = (
            "SETUP_SETTLEMENT"
            if state.current_prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT
            else "SETUP_ROAD"
        )
        building_count = len(state.board.buildings)
        phase: dict[str, Any] = {
            "kind": kind,
            "actor": actor,
            "reverse": (
                building_count >= len(state.colors)
                if kind == "SETUP_SETTLEMENT"
                else building_count > len(state.colors)
            ),
        }
        if kind == "SETUP_ROAD":
            phase["settlement"] = state.action_records[-1].action.value
        return phase
    if state.current_prompt == ActionPrompt.DISCARD:
        return {
            "kind": "DISCARD",
            "actor": actor,
            "remaining": discard_counts[state.current_player_index],
        }
    if state.current_prompt == ActionPrompt.MOVE_ROBBER:
        return {"kind": "ROBBER", "actor": actor, "resume_post_roll": resume_post_roll}
    if state.is_road_building and state.free_roads_available:
        return {
            "kind": "FREE_ROAD",
            "actor": actor,
            "remaining": state.free_roads_available,
            "resume_post_roll": resume_post_roll,
        }
    if state.current_prompt == ActionPrompt.DECIDE_TRADE:
        return {"kind": "TRADE_RESPONSE", "actor": actor}
    if state.current_prompt == ActionPrompt.DECIDE_ACCEPTEES:
        return {"kind": "CHOOSE_ACCEPTER", "actor": actor}
    return {"kind": "POST_ROLL" if resume_post_roll else "PRE_ROLL", "actor": actor}


def snapshot_compat(game: Game, map_name: str) -> dict[str, Any]:
    """Emit the exact `FixtureState` schema from `export_fixtures.py` without requiring
    upstream-only `state.discard_counts`."""
    state = game.state
    board = state.board
    colors = [color.value for color in state.colors]
    players = []
    for index, color in enumerate(state.colors):
        prefix = f"P{index}_"
        players.append(
            {
                "color": color.value,
                "hand": [
                    state.player_state[prefix + f"{resource}_IN_HAND"]
                    for resource in RESOURCES
                ],
                "dev": [
                    state.player_state[prefix + f"{card}_IN_HAND"]
                    for card in DEVELOPMENT_CARDS
                ],
                "eligible_dev": [
                    state.player_state[prefix + f"{card}_OWNED_AT_START"]
                    for card in DEVELOPMENT_CARDS[:-1]
                ],
                "played_dev": state.player_state[
                    prefix + "HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"
                ],
                "pieces": [
                    state.player_state[prefix + "ROADS_AVAILABLE"],
                    state.player_state[prefix + "SETTLEMENTS_AVAILABLE"],
                    state.player_state[prefix + "CITIES_AVAILABLE"],
                ],
                "played_knights": state.player_state[prefix + "PLAYED_KNIGHT"],
                "longest_road_length": board.road_lengths[color],
                "has_longest_road": state.player_state[prefix + "HAS_ROAD"],
                "has_largest_army": state.player_state[prefix + "HAS_ARMY"],
                "has_rolled": state.player_state[prefix + "HAS_ROLLED"],
            }
        )
    buildings: list[Any] = [None] * 54
    for node, (color, kind) in board.buildings.items():
        buildings[node] = [color.value, kind]
    roads = [
        [list(edge), color.value]
        for edge, color in sorted(board.roads.items())
        if edge[0] < edge[1]
    ]
    ports = [
        {
            "resource": port.resource,
            "nodes": sorted(
                port.nodes[node_ref]
                for node_ref in PORT_DIRECTION_TO_NODEREFS[port.direction]
            ),
        }
        for _, port in sorted(board.map.ports_by_id.items())
    ]
    layout = [
        {"coordinate": list(coord), "resource": tile.resource, "number": tile.number}
        for coord, tile in sorted(board.map.land_tiles.items())
    ]
    dcounts = discard_counts_compat(state)
    return {
        "map": map_name,
        "layout": layout,
        "colors": colors,
        "bank": list(state.resource_freqdeck),
        "development_deck": list(state.development_listdeck),
        "players": players,
        "buildings": buildings,
        "roads": roads,
        "ports": ports,
        "robber": list(board.robber_coordinate),
        "actor": state.current_color().value,
        "turn_owner": state.colors[state.current_turn_index].value,
        "prompt": state.current_prompt.value,
        "phase": phase_value_compat(game, dcounts),
        "initial_build": state.is_initial_build_phase,
        "discard_counts": dcounts,
        "road_building": state.free_roads_available,
        "trade": normalize(state.current_trade),
        "acceptees": list(state.acceptees),
        "responded": trade_responded(state),
        "turns": state.num_turns,
        "friendly_robber": state.friendly_robber,
    }


def record_position(
    case_id: str, game: Game, map_name: str, eval_fn
) -> dict[str, Any]:
    state = game.state
    evaluations = []
    for color in state.colors:
        expected = eval_fn(game, color)
        terms = python_warlord_terms(game, color)
        if abs(expected - terms["total"]) > 1e-9 * max(1.0, abs(expected)):
            raise AssertionError(
                f"Term breakdown mismatch for {case_id}/{color}: {expected} vs {terms['total']}"
            )
        evaluations.append(
            {
                "color": color.value,
                "value": expected,
                "terms": terms,
                "player_state_longest_road_length": get_longest_road_length(
                    state, color
                ),
                "board_longest_road_length": state.board.road_lengths[color],
            }
        )
    return {
        "case_id": case_id,
        "state": snapshot_compat(game, map_name),
        "evaluations": evaluations,
    }


def sample_game(
    case_prefix: str,
    players: int,
    map_name: str,
    seed: int,
    policy: str,
    target_samples: int,
    eval_fn,
) -> list[dict[str, Any]]:
    random.seed(seed)
    colors = list(Color)[:players]
    player_cls = WeightedRandomPlayer if policy == "weighted" else RandomPlayer
    catan_map = build_map(map_name)
    game = Game([player_cls(c) for c in colors], seed=seed, catan_map=catan_map)

    # Play through the game, collecting candidate snapshots at varied points.
    # Always capture some setup states, midgame/late-game states, and terminal state.
    records: list[dict[str, Any]] = []
    step = 0
    # Deterministic stride chosen to spread samples over typical game lengths.
    stride = 19 if policy == "weighted" else 43
    while game.winning_color() is None and game.state.num_turns < 1000:
        should_capture = (
            step in (0, 2, players * 2, players * 4)
            or (step > players * 4 and step % stride == 0)
        )
        if should_capture and len(records) < target_samples - 1:
            records.append(
                record_position(f"{case_prefix}-s{step:04d}", game, map_name, eval_fn)
            )
        game.play_tick()
        step += 1

    # Capture final (terminal or late) position.
    if len(records) < target_samples:
        records.append(
            record_position(f"{case_prefix}-end-s{step:04d}", game, map_name, eval_fn)
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--target", type=int, default=500)
    args = parser.parse_args()

    eval_fn = warlord_value_fn()
    specs = [
        # (players, map_name, seed, policy, samples_cap)
        (4, "BASE", 101, "weighted", 35),
        (4, "BASE", 102, "weighted", 35),
        (4, "BASE", 103, "weighted", 35),
        (4, "BASE", 104, "weighted", 35),
        (4, "BASE", 105, "weighted", 35),
        (4, "BASE", 106, "weighted", 35),
        (4, "BASE", 107, "weighted", 35),
        (4, "BASE", 108, "weighted", 35),
        (4, "BASE", 109, "random", 30),
        (4, "BASE", 110, "random", 30),
        (4, "TOURNAMENT", 201, "weighted", 35),
        (4, "TOURNAMENT", 202, "weighted", 35),
        (3, "BASE", 301, "weighted", 35),
        (3, "BASE", 302, "weighted", 35),
        (2, "BASE", 401, "weighted", 35),
        (2, "BASE", 402, "weighted", 35),
    ]

    all_records: list[dict[str, Any]] = []
    for players, map_name, seed, policy, cap in specs:
        prefix = f"{map_name.lower()}-{players}p-{policy}-seed{seed}"
        rows = sample_game(prefix, players, map_name, seed, policy, cap, eval_fn)
        all_records.extend(rows)
        if len(all_records) >= args.target:
            all_records = all_records[: args.target]
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        for row in all_records:
            fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")

    total_evals = sum(len(r["evaluations"]) for r in all_records)
    terminal_count = sum(
        1 for r in all_records if r["evaluations"][0]["terms"]["terminal"]
    )
    print(
        f"Exported {len(all_records)} positions ({total_evals} player evaluations, "
        f"{terminal_count} terminal) to {args.output}"
    )


if __name__ == "__main__":
    main()
