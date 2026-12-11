from catanatron.game import Game, is_valid_action
from catanatron.models.player import Color, RandomPlayer
from catanatron.cli.cli_players import parse_cli_string
from catanatron.players.elite_iterative import EliteIterativePlayer


def test_cli_string_registers_elite_iterative_player():
    players = parse_cli_string("EI:0.05,R")

    assert isinstance(players[0], EliteIterativePlayer)
    assert players[0].time_budget_secs == 0.05
    assert players[0].root_order_threshold == 2


def test_elite_iterative_player_returns_valid_action():
    game = None
    for seed in range(20):
        players = [
            EliteIterativePlayer(Color.RED, 0.02),
            RandomPlayer(Color.BLUE),
        ]
        candidate = Game(players, seed=seed)
        if isinstance(candidate.state.current_player(), EliteIterativePlayer):
            game = candidate
            break

    assert game is not None

    player = game.state.current_player()
    action = player.decide(game, game.playable_actions)

    assert is_valid_action(game.playable_actions, game.state, action)
