from catanatron import Game, RandomPlayer, Color
from catanatron.players.overlord import OverlordPlayer
from catanatron.players.elite_iterative import EliteIterativePlayer
from collections import Counter
import time

def run_test():
    winners = []
    num_games = 10
    print(f"Running {num_games} games: Overlord vs Elite vs 2 Randoms")
    
    # 1.0s budget to keep it relatively fast
    budget = 1.0

    for i in range(num_games):
        # Rotate seats to ensure fairness
        players = [
            OverlordPlayer(Color.RED, time_budget_secs=budget),
            EliteIterativePlayer(Color.BLUE, time_budget_secs=budget),
            RandomPlayer(Color.WHITE),
            RandomPlayer(Color.ORANGE),
        ]
        
        start = time.time()
        game = Game(players)
        winner = game.play()
        
        # In Game class, players are in game.state.players
        winner_idx = game.state.color_to_index[winner]
        winner_player = game.state.players[winner_idx]
        winners.append(type(winner_player).__name__)
        
        print(f"Game {i+1} won by {winners[-1]} in {time.time() - start:.1f}s")

    counts = Counter(winners)
    print("\nResults:")
    for player_type, count in counts.items():
        print(f"{player_type}: {count} wins")

if __name__ == "__main__":
    run_test()
