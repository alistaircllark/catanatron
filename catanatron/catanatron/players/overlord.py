from dataclasses import dataclass
import time
from typing import List, Dict, Tuple, Optional
from catanatron.game import Game
from catanatron.models.enums import ActionType, Action
from catanatron.players.smart_iterative import SmartIterativePlayer
from catanatron.players.tree_search_utils import execute_spectrum, list_prunned_actions
from catanatron.players.value import get_value_fn

# Strategic bonuses for move ordering at all depths
MOVE_TYPE_WEIGHTS = {
    ActionType.BUILD_CITY: 10000,
    ActionType.BUILD_SETTLEMENT: 8000,
    ActionType.BUY_DEVELOPMENT_CARD: 3000,
    ActionType.PLAY_KNIGHT_CARD: 2500,
    ActionType.PLAY_MONOPOLY: 2000,
    ActionType.PLAY_YEAR_OF_PLENTY: 2000,
    ActionType.PLAY_ROAD_BUILDING: 1500,
    ActionType.BUILD_ROAD: 500,
    ActionType.ROLL: 100,
    ActionType.MARITIME_TRADE: 50,
    ActionType.END_TURN: 0,
}

class OverlordPlayer(SmartIterativePlayer):
    """
    Advanced Catan AI designed to beat EliteIterativePlayer.
    Features:
    1. Transposition Table (state memoization)
    2. Improved Move Ordering at all depths with leader-targeting
    3. Dynamically adjusted time budget
    4. Enhanced Quiescence Search for buildings
    """
    @dataclass(frozen=True)
    class Params:
        time_budget_secs: float = 1.9
        use_pruning: bool = True

    def __init__(self, color, time_budget_secs=1.9, use_pruning=True):
        if isinstance(time_budget_secs, self.Params):
            params = time_budget_secs
        else:
            params = self.Params(
                time_budget_secs=float(time_budget_secs),
                use_pruning=str(use_pruning).lower() != "false",
            )
        super().__init__(color, params.time_budget_secs, params.use_pruning)
        self.params = params
        self.transposition_table: Dict[bytes, float] = {}
        self.value_fn = get_value_fn("contender_fn", None)
        self.nodes_visited = 0

    def __repr__(self):
        return super().__repr__() + "(Overlord)"

    def decide(self, game: Game, playable_actions):
        actions = list_prunned_actions(game) if self.use_pruning else list(playable_actions)
        if len(actions) == 1:
            return actions[0]

        self.deadline = time.time() + self.get_dynamic_budget(game)
        self.transposition_table = {}
        self.nodes_visited = 0
        
        # Initial ordering for the root
        actions = self.order_moves(game, actions)
        best_action = actions[0]
        
        depth = 1
        while time.time() < self.deadline:
            try:
                # Move ordering at root: try previous best_action first
                if best_action in actions:
                    actions.remove(best_action)
                    actions.insert(0, best_action)
                
                action, val = self.alphabeta_optimized(game.copy(), depth, float('-inf'), float('inf'))
                if action is not None:
                    best_action = action
                depth += 1
                if val > 1e14: 
                    break
            except TimeoutError:
                break
                
        return best_action

    def get_dynamic_budget(self, game: Game) -> float:
        vps = game.state.player_state[f"P{game.state.color_to_index[self.color]}_VICTORY_POINTS"]
        if vps >= 8:
            return self.time_budget_secs * 1.3
        if game.state.is_initial_build_phase:
            return self.time_budget_secs * 1.2
        return self.time_budget_secs

    def get_state_hash(self, game: Game) -> bytes:
        state = game.state
        h = hash((
            tuple(state.player_state.values()),
            tuple(sorted(state.board.buildings.items())),
            tuple(sorted(state.board.roads.items())),
            state.current_player_index,
            state.board.robber_coordinate
        ))
        return h.to_bytes(8, 'big', signed=True)

    def alphabeta_optimized(self, game: Game, depth: int, alpha: float, beta: float):
        if time.time() >= self.deadline:
            raise TimeoutError()
            
        state_hash = self.get_state_hash(game)
        if state_hash in self.transposition_table:
            return None, self.transposition_table[state_hash]

        if depth == 0 or game.winning_color() is not None:
            val = self.quiescence_eval(game)
            self.transposition_table[state_hash] = val
            return None, val
            
        self.nodes_visited += 1
        maximizing_player = game.state.current_color() == self.color
        
        # Null Move Pruning (simplified): 
        # If it's not our turn and our value is already very low, we might be in a bad branch.
        # But for Catan, a better Null Move is: if it's NOT our turn, and even without
        # the opponent doing anything our value is low, we might prune.
        # Actually, let's do a "Shallow Search" pruning:
        if depth >= 3 and not maximizing_player:
            # If a depth-1 search already shows this branch is bad for us, prune it.
            _, shallow_val = self.alphabeta_optimized(game.copy(), 1, alpha, beta)
            if shallow_val < alpha - 1e7: # Significant drop
                return None, shallow_val

        actions = list_prunned_actions(game) if self.use_pruning else game.playable_actions
        
        if not actions:
            return None, self.value_fn(game, self.color)

        actions = self.order_moves(game, actions)

        best_action = None
        if maximizing_player:
            best_value = float('-inf')
            for action in actions:
                outcomes = execute_spectrum(game, action)
                expected_value = 0
                for outcome, proba in outcomes:
                    _, val = self.alphabeta_optimized(outcome, depth - 1, alpha, beta)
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
                    _, val = self.alphabeta_optimized(outcome, depth - 1, alpha, beta)
                    expected_value += proba * val
                    
                if expected_value < best_value:
                    best_value = expected_value
                    best_action = action
                    
                beta = min(beta, best_value)
                if beta <= alpha:
                    break
        
        self.transposition_table[state_hash] = best_value
        return best_action, best_value

    def quiescence_eval(self, game: Game) -> float:
        current_val = self.value_fn(game, self.color)
        if game.state.current_color() != self.color:
            return current_val
            
        actions = game.playable_actions
        build_actions = [a for a in actions if a.action_type in [ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY]]
        
        if not build_actions:
            return current_val
            
        best_q_val = current_val
        for action in build_actions:
            game_copy = game.copy()
            game_copy.execute(action)
            q_val = self.value_fn(game_copy, self.color)
            if q_val > best_q_val:
                best_q_val = q_val
                
        return best_q_val

    def order_moves(self, game: Game, actions: List[Action]) -> List[Action]:
        leader_color = None
        max_vps = -1
        for color in game.state.colors:
            vps = game.state.player_state[f"P{game.state.color_to_index[color]}_VICTORY_POINTS"]
            if vps > max_vps:
                max_vps = vps
                leader_color = color

        def score_action(a):
            base = MOVE_TYPE_WEIGHTS.get(a.action_type, 0)
            if a.action_type in [ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY]:
                base += 500
            if a.action_type == ActionType.MOVE_ROBBER:
                _, robbed_color = a.value
                if robbed_color == leader_color and leader_color != self.color:
                    base += 1000
                elif robbed_color == self.color:
                    base -= 500
            if a.action_type == ActionType.BUY_DEVELOPMENT_CARD:
                base += 200
            return base

        return sorted(actions, key=score_action, reverse=True)
