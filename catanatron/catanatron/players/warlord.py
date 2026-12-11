"""WarlordPlayer: own-turn expectimax planner with a multi-opponent value function.

Design notes (why it differs from the Smart/Elite/Overlord family):

* Search only plans *our own* turn (build/trade/dev-card sequencing, plus the
  dice roll when we decide before rolling). Every chance node (dice, dev-card
  draws, robber steals) is a true expectation, and there are no min nodes, so
  there is no alpha-beta window to corrupt the expectations. Opponent turns are
  left to the static evaluation instead of a paranoid "everyone minimises me"
  model, which is a poor fit for 4-player Catan.
* Iterative deepening with a time budget; each completed depth re-orders the
  root, and the last *completed* depth's choice is used.
* Inner nodes use a beam: children are pre-scored statically and only the best
  few are expanded, which keeps maritime-trade / road branching affordable.
* The value function penalises every opponent's production weighted by how
  close they are to winning, so robber placement and blocking target the
  leader rather than whoever happens to sit next to us.
* Hand value is plan-aware: cards count towards a city / settlement / road /
  dev card only when that build is actually possible, and is weighted above
  road reachability. Without this, deeper search "discovers" trading away a
  nearly-complete city to lay a road (the contender weights value a hand at
  ~1e2 vs ~1e4 for a road), which is why deeper search made the
  contender-based bots *weaker* than one-ply greedy play.
* Dev cards in hand are valued (~a third of a build's progress) so it still
  buys them when it can't build; hidden VP cards are not counted at full VP
  weight, because doing so made the expectimax buy dev cards over everything.
"""
from dataclasses import dataclass
import json
import os
import time

from catanatron.game import Game
from catanatron.models.player import Player
from catanatron.models.enums import RESOURCES, SETTLEMENT, CITY, ActionType
from catanatron.features import reachability_features
from catanatron.models.map import number_probability
from catanatron.state_functions import (
    get_longest_road_length,
    get_played_dev_cards,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)
from catanatron.players.tree_search_utils import execute_spectrum, list_prunned_actions


WIN_VALUE = 1e18

WARLORD_WEIGHTS = {
    "vps": 3e14,
    "enemy_max_vps": -2e13,
    "production": 1e8,
    "variety": 1e8 * 4 * 2.778 / 100,
    "enemy_production": -1e8,
    "enemy_threat_slope": 0.3,  # extra weight per visible enemy VP
    "num_tiles": 3,
    "reachable_production_0": 2,
    "reachable_production_1": 1e4,
    "buildable_nodes": 1e3,
    "longest_road": 12,
    "hand_synergy": 1e2,
    "city_progress": 6e4,
    "settlement_progress": 4e4,
    "road_progress": 5e3,
    "dev_progress": 3e3,
    "hand_resources": 2.5,
    "discard_penalty": -3,
    "hand_devs": 3e4,
    "army_size": 1e4,
    "count_hidden_vps": False,
}


def _production_by_resource(state, color, robber_tile):
    """Expected cards per roll for each resource (robbed tile excluded)."""
    adjacent_tiles = state.board.map.adjacent_tiles
    prod = dict.fromkeys(RESOURCES, 0.0)
    buildings = state.buildings_by_color[color]
    for multiplier, nodes in ((1, buildings[SETTLEMENT]), (2, buildings[CITY])):
        for node_id in nodes:
            for tile in adjacent_tiles[node_id]:
                if tile.resource is None or tile is robber_tile:
                    continue
                prod[tile.resource] += multiplier * number_probability(tile.number)
    return prod


def warlord_value_fn(params=None):
    params = {**WARLORD_WEIGHTS, **(params or {})}

    def fn(game: Game, color):
        state = game.state
        winner = game.winning_color()
        if winner is not None:
            return WIN_VALUE if winner == color else -WIN_VALUE

        board = state.board
        robber_tile = board.map.tiles[board.robber_coordinate]
        key = player_key(state, color)
        ps = state.player_state

        # --- our economy
        prod = _production_by_resource(state, color, robber_tile)
        production = sum(prod.values())
        variety = sum(1 for v in prod.values() if v > 0)

        # --- opponents: production weighted by threat (visible VPs)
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

        # --- expansion potential
        reach = reachability_features(game, color, 2)
        reach0 = sum(reach[f"P0_0_ROAD_REACHABLE_{r}"] for r in RESOURCES)
        reach1 = sum(reach[f"P0_1_ROAD_REACHABLE_{r}"] for r in RESOURCES)
        num_buildable = len(board.buildable_node_ids(color))

        owned_tiles = set()
        buildings = state.buildings_by_color[color]
        for n in buildings[SETTLEMENT] + buildings[CITY]:
            owned_tiles.update(board.map.adjacent_tiles[n])

        # --- hand
        wheat = ps[f"{key}_WHEAT_IN_HAND"]
        ore = ps[f"{key}_ORE_IN_HAND"]
        sheep = ps[f"{key}_SHEEP_IN_HAND"]
        brick = ps[f"{key}_BRICK_IN_HAND"]
        wood = ps[f"{key}_WOOD_IN_HAND"]
        distance_to_city = (max(2 - wheat, 0) + max(3 - ore, 0)) / 5.0
        distance_to_settlement = (
            max(1 - wheat, 0) + max(1 - sheep, 0) + max(1 - brick, 0) + max(1 - wood, 0)
        ) / 4.0
        hand_synergy = (2 - distance_to_city - distance_to_settlement) / 2

        # Plan-aware hand value: only reward progress towards builds that are
        # actually possible, so search won't trade away a nearly-complete city
        # just to lay a road.
        can_city = len(buildings[SETTLEMENT]) > 0 and ps[f"{key}_CITIES_AVAILABLE"] > 0
        can_settle = num_buildable > 0 and ps[f"{key}_SETTLEMENTS_AVAILABLE"] > 0
        plan_value = 0.0
        if can_city:
            plan_value += params["city_progress"] * (min(wheat, 2) + min(ore, 3)) / 5.0
        if can_settle:
            plan_value += params["settlement_progress"] * (
                min(wheat, 1) + min(sheep, 1) + min(brick, 1) + min(wood, 1)
            ) / 4.0
        elif ps[f"{key}_ROADS_AVAILABLE"] > 0:
            plan_value += params["road_progress"] * (min(wood, 1) + min(brick, 1)) / 2.0
        plan_value += params["dev_progress"] * (min(ore, 1) + min(wheat, 1) + min(sheep, 1)) / 3.0
        num_in_hand = player_num_resource_cards(state, color)
        discard_penalty = params["discard_penalty"] if num_in_hand > 7 else 0

        vp_field = "ACTUAL_VICTORY_POINTS" if params["count_hidden_vps"] else "VICTORY_POINTS"
        longest_road_factor = params["longest_road"] if num_buildable == 0 else 0.1

        return float(
            ps[f"{key}_{vp_field}"] * params["vps"]
            + enemy_max_vps * params["enemy_max_vps"]
            + production * params["production"]
            + variety * params["variety"]
            + enemy_production * params["enemy_production"]
            + reach0 * params["reachable_production_0"]
            + reach1 * params["reachable_production_1"]
            + num_buildable * params["buildable_nodes"]
            + len(owned_tiles) * params["num_tiles"]
            + hand_synergy * params["hand_synergy"]
            + plan_value
            + num_in_hand * params["hand_resources"]
            + discard_penalty
            + get_longest_road_length(state, color) * longest_road_factor
            + player_num_dev_cards(state, color) * params["hand_devs"]
            + get_played_dev_cards(state, color, "KNIGHT") * params["army_size"]
        )

    return fn


class _Timeout(Exception):
    pass


def warlord_prune(game: Game):
    """list_prunned_actions, but robber moves consider *every* opponent.

    The shared pruner keeps a single robber move aimed at the first opponent in
    seat order, which in 4-player games often ignores the leader. Here we keep
    every robber move that blocks an opponent and does not block ourselves, and
    let the search/value function pick the target.
    """
    playable = game.playable_actions
    if not any(a.action_type == ActionType.MOVE_ROBBER for a in playable):
        return list_prunned_actions(game)

    state = game.state
    me = state.current_color()
    board_map = state.board.map

    def touched(color):
        tiles = set()
        for n in state.buildings_by_color[color][SETTLEMENT] + state.buildings_by_color[color][CITY]:
            tiles.update(board_map.adjacent_tiles[n])
        return tiles

    my_tiles = touched(me)
    enemy_tiles = set()
    for c in state.colors:
        if c != me:
            enemy_tiles |= touched(c)

    kept = []
    for a in playable:
        if a.action_type != ActionType.MOVE_ROBBER:
            kept.append(a)
            continue
        tile = board_map.tiles[a.value[0]]
        if tile in enemy_tiles and tile not in my_tiles:
            kept.append(a)
    if not any(a.action_type == ActionType.MOVE_ROBBER for a in kept):
        return list(playable)
    return kept


class WarlordPlayer(Player):
    """Own-turn expectimax planner.

    CLI params: TIME_BUDGET_SECS (default 1.5), BEAM (default 6), MAX_DEPTH (default 6).
    """

    @dataclass(frozen=True)
    class Params:
        time_budget_secs: float = 1.5
        beam: int = 6
        max_depth: int = 6

    def __init__(self, color, time_budget_secs=1.5, beam=6, max_depth=6, is_bot=True):
        if isinstance(time_budget_secs, self.Params):
            params = time_budget_secs
        else:
            params = self.Params(
                time_budget_secs=float(time_budget_secs),
                beam=int(beam),
                max_depth=int(max_depth),
            )
        super().__init__(color, params)
        self.time_budget_secs = self.params.time_budget_secs
        self.beam = self.params.beam
        self.max_depth = self.params.max_depth
        self.value_fn = warlord_value_fn()
        self.deadline = 0.0

    def __repr__(self):
        return super().__repr__() + f"(budget={self.time_budget_secs},beam={self.beam})"

    def _prune(self, game):
        return warlord_prune(game)

    # ---- search -----------------------------------------------------------
    def decide(self, game: Game, playable_actions):
        actions = self._prune(game)
        if len(actions) <= 1:
            return actions[0] if actions else playable_actions[0]

        self.deadline = time.time() + self.time_budget_secs
        # depth-1 is always completed (no timeout) so we never fall back to random.
        scored = [(self._q(game, a, 1, check_time=False), a) for a in actions]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_action = scored[0][1]
        ordered = [a for _, a in scored]

        depth = 2
        while depth <= self.max_depth and time.time() < self.deadline:
            try:
                results = [(self._q(game, a, depth), a) for a in ordered]
            except _Timeout:
                break
            results.sort(key=lambda x: x[0], reverse=True)
            best_action = results[0][1]
            ordered = [a for _, a in results]
            depth += 1
        return best_action

    def _q(self, game, action, depth, check_time=True):
        total = 0.0
        for outcome, proba in execute_spectrum(game, action):
            total += proba * self._v(outcome, depth - 1, check_time)
        return total

    def _v(self, game, depth, check_time=True):
        if check_time and time.time() >= self.deadline:
            raise _Timeout()
        if (
            depth <= 0
            or game.winning_color() is not None
            or game.state.current_color() != self.color
        ):
            return self.value_fn(game, self.color)

        actions = self._prune(game)
        if not actions:
            return self.value_fn(game, self.color)

        if depth == 1:
            # last ply: children are static leaves, so beam pre-scoring would
            # just compute the same values twice
            return max(self._q(game, a, 1, check_time) for a in actions)

        if len(actions) > self.beam:
            # cheap static pre-score; dice/dev outcomes are averaged as usual
            prescored = sorted(
                actions,
                key=lambda a: self._q(game, a, 1, check_time),
                reverse=True,
            )
            actions = prescored[: self.beam]

        return max(self._q(game, a, depth, check_time) for a in actions)


# ---------------------------------------------------------------------------
# Learned-value variant
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "data", "warlord_value.json")


class LearnedValue:
    """Pure-Python MLP inference over warlord_features (logit of P(win))."""

    def __init__(self, path=DEFAULT_MODEL_PATH):
        from catanatron.players.warlord_features import FEATURE_NAMES, extract_features

        with open(path) as f:
            spec = json.load(f)
        assert spec["feature_names"] == FEATURE_NAMES, "model/feature mismatch"
        self.extract = extract_features
        self.mean = spec["mean"]
        self.inv_std = [1.0 / s for s in spec["std"]]
        self.layers = [(layer["W"], layer["b"]) for layer in spec["layers"]]

    def logit(self, game, color):
        x = [(v - m) * s for v, m, s in zip(self.extract(game, color), self.mean, self.inv_std)]
        last = len(self.layers) - 1
        for i, (W, b) in enumerate(self.layers):
            x = [sum(w * xi for w, xi in zip(row, x)) + bi for row, bi in zip(W, b)]
            if i != last:
                x = [v if v > 0 else 0.0 for v in x]
        return x[0]

    def __call__(self, game, color):
        winner = game.winning_color()
        if winner is not None:
            return WIN_VALUE if winner == color else -WIN_VALUE
        return self.logit(game, color)


class WarlordNetPlayer(WarlordPlayer):
    """Warlord search with a learned leaf evaluation.

    BLEND = 0 uses only the learned logit; BLEND > 0 adds the hand-tuned value
    scaled down by BLEND (a soft tie-breaker that keeps build priorities).
    CLI params: TIME_BUDGET_SECS, BEAM, MAX_DEPTH, BLEND, MODEL_PATH.
    """

    def __init__(self, color, time_budget_secs=1.5, beam=6, max_depth=6, blend=0.0,
                 model_path=DEFAULT_MODEL_PATH, is_bot=True):
        super().__init__(color, time_budget_secs, beam, max_depth, is_bot)
        self.learned = LearnedValue(model_path)
        self.blend = float(blend)
        hand = warlord_value_fn()
        if self.blend < 0:
            # hand value leads; learned logit breaks ties (|BLEND| per logit)
            tb = -self.blend
            self.value_fn = lambda g, c: hand(g, c) + tb * self.learned.logit(g, c) \
                if g.winning_color() is None else hand(g, c)
        elif self.blend > 0:
            scale = self.blend / 3e14  # 1 VP of hand value == BLEND logits
            self.value_fn = lambda g, c: self.learned(g, c) + scale * hand(g, c) \
                if g.winning_color() is None else self.learned(g, c)
        else:
            self.value_fn = self.learned
