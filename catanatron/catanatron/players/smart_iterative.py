from dataclasses import dataclass
import time

from catanatron.game import Game
from catanatron.models.player import Player
from catanatron.players.tree_search_utils import execute_spectrum, list_prunned_actions
from catanatron.players.value import get_value_fn

class SmartIterativePlayer(Player):
    """
    The ultimate Catan bot for the Python framework.
    Uses Iterative Deepening Alpha-Beta ExpectiMinimax to search as deeply as
    possible within a time budget, looking into opponent turns.
    Evaluates leaf states using the highly-optimized contender value function.
    First param is TIME_BUDGET_SECS.
    """
    @dataclass(frozen=True)
    class Params:
        time_budget_secs: float = 1.5
        use_pruning: bool = True

    def __init__(self, color, time_budget_secs=1.5, use_pruning=True):
        if isinstance(time_budget_secs, self.Params):
            params = time_budget_secs
        else:
            params = self.Params(
                time_budget_secs=float(time_budget_secs),
                use_pruning=str(use_pruning).lower() != "false",
            )
        super().__init__(color, params)
        self.time_budget_secs = self.params.time_budget_secs
        self.use_pruning = self.params.use_pruning
        self.value_fn = get_value_fn("contender_fn", None)
        self.deadline = 0

    def decide(self, game: Game, playable_actions):
        actions = list_prunned_actions(game) if self.use_pruning else playable_actions
        if len(actions) == 1:
            return actions[0]

        self.deadline = time.time() + self.time_budget_secs
        
        best_action = game.state.random.choice(actions)
        
        # Iterative Deepening
        depth = 1
        while time.time() < self.deadline:
            try:
                # Move ordering at root: try previous best_action first
                if best_action in actions:
                    actions.remove(best_action)
                    actions.insert(0, best_action)
                
                action, _ = self.alphabeta(game.copy(), depth, float('-inf'), float('inf'))
                if action is not None:
                    best_action = action
                depth += 1
            except TimeoutError:
                break
                
        return best_action
        
    def alphabeta(self, game: Game, depth: int, alpha: float, beta: float):
        if time.time() >= self.deadline:
            raise TimeoutError()
            
        if depth == 0 or game.winning_color() is not None:
            return None, self.value_fn(game, self.color)
            
        maximizing_player = game.state.current_color() == self.color
        actions = list_prunned_actions(game) if self.use_pruning else game.playable_actions
        
        if not actions:
            return None, self.value_fn(game, self.color)

        best_action = None
        
        if maximizing_player:
            best_value = float('-inf')
            for action in actions:
                outcomes = execute_spectrum(game, action)
                expected_value = 0
                for outcome, proba in outcomes:
                    _, val = self.alphabeta(outcome, depth - 1, alpha, beta)
                    expected_value += proba * val
                    
                if expected_value > best_value:
                    best_value = expected_value
                    best_action = action
                    
                alpha = max(alpha, best_value)
                if alpha >= beta:
                    break
        else:
            best_value = float('inf')
            for action in actions:
                outcomes = execute_spectrum(game, action)
                expected_value = 0
                for outcome, proba in outcomes:
                    _, val = self.alphabeta(outcome, depth - 1, alpha, beta)
                    expected_value += proba * val
                    
                if expected_value < best_value:
                    best_value = expected_value
                    best_action = action
                    
                beta = min(beta, best_value)
                if beta <= alpha:
                    break
                
        return best_action, best_value
