from catanatron import Game, RandomPlayer, Color
from catanatron.players.expansionist import EconomicExpansionistPlayer
from collections import Counter

def run_test():
    winners = []
    num_games = 100
    print(f"Running {num_games} games...")
    for i in range(num_games):
        players = [
            EconomicExpansionistPlayer(Color.RED),
            RandomPlayer(Color.BLUE),
            RandomPlayer(Color.WHITE),
            RandomPlayer(Color.ORANGE),
        ]
        game = Game(players)
        winner = game.play()
        winners.append(winner)
        if (i+1) % 10 == 0:
            print(f"Finished {i+1} games")

    counts = Counter(winners)
    print("\nResults:")
    for color, count in counts.items():
        print(f"{color}: {count} wins")

if __name__ == "__main__":
    run_test()
