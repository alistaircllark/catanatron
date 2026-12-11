from dataclasses import dataclass
import math
import time
from collections import defaultdict

from catanatron.game import Game
from catanatron.models.player import Player
from catanatron.models.enums import ActionType
from catanatron.players.playouts import decide_fn
from catanatron.players.weighted_random import WEIGHTS_BY_ACTION_TYPE
from catanatron.players.tree_search_utils import execute_spectrum, list_prunned_actions

SIMULATIONS = 10
epsilon = 1e-8
EXP_C = 2**0.5


def heuristic_decide_fn(player, game, playable_actions):
    """Favor actions that build and progress the game.
    Uses an epsilon-greedy approach with WeightedRandom player logic to ensure
    sufficient exploration while heavily biasing toward sensible plays.
    """
    if game.state.random.random() < 0.2:
        return game.state.random.choice(playable_actions)
        
    bloated_actions = []
    for action in playable_actions:
        weight = WEIGHTS_BY_ACTION_TYPE.get(action.action_type, 1)
        bloated_actions.extend([action] * weight)

    return game.state.random.choice(bloated_actions)


def run_heuristic_playout(action_applied_game_copy):
    game_copy = action_applied_game_copy.copy()
    game_copy.play(decide_fn=heuristic_decide_fn)
    return game_copy.winning_color()


class HeuristicMCTSPlayer(Player):
    @dataclass(frozen=True)
    class Params:
        num_simulations: int = SIMULATIONS
        prunning: bool = False

    def __init__(self, color, num_simulations=SIMULATIONS, prunning=False):
        if isinstance(num_simulations, self.Params):
            params = num_simulations
        else:
            params = self.Params(
                num_simulations=int(num_simulations),
                prunning=(
                    prunning.lower() != "false"
                    if isinstance(prunning, str)
                    else bool(prunning)
                ),
            )
        super().__init__(color, params)
        self.num_simulations = self.params.num_simulations
        self.prunning = self.params.prunning

    def decide(self, game: Game, playable_actions):
        actions = list_prunned_actions(game) if self.prunning else playable_actions
        if len(actions) == 1:
            return actions[0]

        start = time.time()
        root = HeuristicStateNode(self.color, game.copy(), None, self.prunning)
        for _ in range(self.num_simulations):
            root.run_simulation()

        return root.choose_best_action()

    def __repr__(self):
        return super().__repr__() + f"({self.num_simulations}:{self.prunning})"


class HeuristicStateNode:
    def __init__(self, color, game: Game, parent, prunning=False):
        self.level = 0 if parent is None else parent.level + 1
        self.color = color
        self.parent = parent
        self.game = game
        self.children = []
        self.prunning = prunning

        self.wins = 0
        self.visits = 0
        self.result = None

    def run_simulation(self):
        tmp = self
        tmp.visits += 1
        while not tmp.is_leaf():
            tmp = tmp.select()
            tmp.visits += 1

        if not tmp.is_terminal():
            tmp.expand()
            tmp = tmp.select()
            tmp.visits += 1
            result = tmp.playout()
        else:
            result = self.game.winning_color()

        tmp.backpropagate(result == self.color)

    def is_leaf(self):
        return len(self.children) == 0

    def is_terminal(self):
        return self.game.winning_color() is not None

    def expand(self):
        children = defaultdict(list)
        playable_actions = self.game.playable_actions
        actions = list_prunned_actions(self.game) if self.prunning else playable_actions
        for action in actions:
            outcomes = execute_spectrum(self.game, action)
            for state, proba in outcomes:
                children[action].append(
                    (HeuristicStateNode(self.color, state, self, self.prunning), proba)
                )
        self.children = children

    def select(self):
        # Tree Policy: UCB1 algorithm (Explore + Exploit)
        scores = []
        for action in self.game.playable_actions:
            score = self.action_children_expected_score(action)
            scores.append(score)

        idx = max(range(len(scores)), key=lambda i: scores[i])
        action = self.game.playable_actions[idx]

        # Stochastically select child node taking into account dice/card probabilities
        children = self.children[action]
        children_states = list(map(lambda c: c[0], children))
        children_probas = list(map(lambda c: c[1], children))
        return self.game.state.random.choices(
            children_states, weights=children_probas, k=1
        )[0]

    def choose_best_action(self):
        # Final Action Selection: Pure Exploitation (highest expected win rate)
        scores = []
        for action in self.game.playable_actions:
            score = self.action_expected_win_rate(action)
            scores.append(score)

        idx = max(range(len(scores)), key=lambda i: scores[i])
        action = self.game.playable_actions[idx]
        return action

    def action_expected_win_rate(self, action):
        score = 0
        if action not in self.children:
             return 0
        for child, proba in self.children[action]:
            score += proba * (child.wins / (child.visits + epsilon))
        return score

    def action_children_expected_score(self, action):
        score = 0
        if action not in self.children:
             return 0
        for child, proba in self.children[action]:
            score += proba * (
                child.wins / (child.visits + epsilon)
                + EXP_C
                * (math.log(self.visits + epsilon) / (child.visits + epsilon)) ** 0.5
            )
        return score

    def playout(self):
        return run_heuristic_playout(self.game)

    def backpropagate(self, value):
        self.wins += value
        tmp = self
        while tmp.parent is not None:
            tmp = tmp.parent
            tmp.wins += value
