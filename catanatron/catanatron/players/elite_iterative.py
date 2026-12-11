import time
from dataclasses import dataclass
from typing import List

from catanatron.game import Game
from catanatron.models.enums import ActionType
from catanatron.players.smart_iterative import SmartIterativePlayer
from catanatron.players.tree_search_utils import execute_spectrum, list_prunned_actions


@dataclass
class RootActionScore:
    action: object
    score: float


ROOT_ACTION_BONUSES = {
    ActionType.BUILD_CITY: 1_000_000,
    ActionType.BUILD_SETTLEMENT: 700_000,
    ActionType.PLAY_MONOPOLY: 600_000,
    ActionType.PLAY_YEAR_OF_PLENTY: 500_000,
    ActionType.PLAY_ROAD_BUILDING: 450_000,
    ActionType.PLAY_KNIGHT_CARD: 350_000,
    ActionType.BUY_DEVELOPMENT_CARD: 250_000,
    ActionType.BUILD_ROAD: 150_000,
    ActionType.END_TURN: -75_000,
}


class EliteIterativePlayer(SmartIterativePlayer):
    """
    Improved SmartIterativePlayer that preserves the same inner alpha-beta
    search, but uses a smarter per-move time budget and a one-ply root move
    ordering pass so the fixed search time is spent on the most promising
    candidate actions first.

    First param is TIME_BUDGET_SECS (default 1.9).
    """

    @dataclass(frozen=True)
    class Params:
        time_budget_secs: float = 1.9
        use_pruning: bool = True
        root_order_threshold: int = 2

    def __init__(
        self,
        color,
        time_budget_secs=1.9,
        use_pruning=True,
        root_order_threshold=2,
    ):
        if isinstance(time_budget_secs, self.Params):
            params = time_budget_secs
        else:
            params = self.Params(
                time_budget_secs=float(time_budget_secs),
                use_pruning=str(use_pruning).lower() != "false",
                root_order_threshold=int(root_order_threshold),
            )
        super().__init__(color, params.time_budget_secs, params.use_pruning)
        self.params = params
        self.root_order_threshold = self.params.root_order_threshold

    def __repr__(self) -> str:
        return (
            super().__repr__()
            + f"(root_order_threshold={self.root_order_threshold})"
        )

    def decide(self, game: Game, playable_actions):
        actions = (
            list_prunned_actions(game) if self.use_pruning else list(playable_actions)
        )
        if len(actions) == 1:
            return actions[0]

        ordered_actions = self.order_root_actions(game, actions)
        self.deadline = time.time() + self.get_time_budget(game, ordered_actions)

        best_action = ordered_actions[0]
        depth = 1
        while time.time() < self.deadline:
            try:
                if best_action in ordered_actions:
                    ordered_actions.remove(best_action)
                    ordered_actions.insert(0, best_action)

                action, _ = self.alphabeta(
                    game.copy(),
                    depth,
                    float("-inf"),
                    float("inf"),
                    root_actions=ordered_actions,
                )
                if action is not None:
                    best_action = action
                depth += 1
            except TimeoutError:
                break

        return best_action

    def get_time_budget(self, game: Game, actions) -> float:
        budget = self.time_budget_secs
        num_actions = len(actions)

        if game.state.is_initial_build_phase:
            budget *= 1.5
        elif num_actions >= 12:
            budget *= 1.25
        elif num_actions >= self.root_order_threshold:
            budget *= 1.1
        elif num_actions <= 3:
            budget *= 0.6
        elif num_actions <= 5:
            budget *= 0.8

        return min(budget, self.time_budget_secs * 1.5)

    def order_root_actions(self, game: Game, actions) -> List[object]:
        if not game.state.is_initial_build_phase and len(actions) < self.root_order_threshold:
            return list(actions)

        scored_actions = []
        for action in actions:
            outcomes = execute_spectrum(game, action)
            score = 0.0
            for outcome, probability in outcomes:
                score += probability * self.value_fn(outcome, self.color)
            score += ROOT_ACTION_BONUSES.get(action.action_type, 0)
            scored_actions.append(RootActionScore(action, score))

        scored_actions.sort(key=lambda item: item.score, reverse=True)
        return [item.action for item in scored_actions]

    def alphabeta(self, game: Game, depth, alpha, beta, root_actions=None):
        if time.time() >= self.deadline:
            raise TimeoutError()

        if depth == 0 or game.winning_color() is not None:
            return None, self.value_fn(game, self.color)

        maximizing_player = game.state.current_color() == self.color
        actions = (
            list(root_actions)
            if root_actions is not None
            else (
                list_prunned_actions(game)
                if self.use_pruning
                else list(game.playable_actions)
            )
        )

        if not actions:
            return None, self.value_fn(game, self.color)

        best_action = None

        if maximizing_player:
            best_value = float("-inf")
            for action in actions:
                outcomes = execute_spectrum(game, action)
                expected_value = 0.0
                for outcome, probability in outcomes:
                    _, value = self.alphabeta(
                        outcome, depth - 1, alpha, beta, root_actions=None
                    )
                    expected_value += probability * value

                if expected_value > best_value:
                    best_value = expected_value
                    best_action = action

                alpha = max(alpha, best_value)
                if alpha >= beta:
                    break
        else:
            best_value = float("inf")
            for action in actions:
                outcomes = execute_spectrum(game, action)
                expected_value = 0.0
                for outcome, probability in outcomes:
                    _, value = self.alphabeta(
                        outcome, depth - 1, alpha, beta, root_actions=None
                    )
                    expected_value += probability * value

                if expected_value < best_value:
                    best_value = expected_value
                    best_action = action

                beta = min(beta, best_value)
                if beta <= alpha:
                    break

        return best_action, best_value
