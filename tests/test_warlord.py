from catanatron.game import Game, is_valid_action
from catanatron.models.player import Color, RandomPlayer
from catanatron.players import register_builtins
from catanatron.registry import REGISTRY
from catanatron.players.warlord import WarlordPlayer, warlord_value_fn, WIN_VALUE

register_builtins()


def test_cli_string_registers_warlord():
    players = REGISTRY.build_all("WL:0.05:4:3,R")
    assert isinstance(players[0], WarlordPlayer)
    assert players[0].time_budget_secs == 0.05
    assert players[0].beam == 4
    assert players[0].max_depth == 3


def test_warlord_returns_valid_actions_through_a_game():
    players = [WarlordPlayer(Color.RED, 0.01), RandomPlayer(Color.BLUE)]
    game = Game(players, seed=7)
    for _ in range(400):
        if game.winning_color() is not None:
            break
        if game.state.current_color() == Color.RED:
            action = players[0].decide(game, game.playable_actions)
            assert is_valid_action(game.playable_actions, game.state, action)
            game.execute(action)
        else:
            game.play_tick()


def test_warlord_beats_random():
    wins = 0
    for seed in range(4):
        players = [WarlordPlayer(Color.RED, 0.01), RandomPlayer(Color.BLUE)]
        if seed % 2:
            players.reverse()
        if Game(players, seed=seed).play() == Color.RED:
            wins += 1
    assert wins >= 3


def test_value_fn_prefers_winning():
    players = [RandomPlayer(Color.RED), RandomPlayer(Color.BLUE)]
    game = Game(players, seed=1)
    game.play()
    winner = game.winning_color()
    loser = Color.BLUE if winner == Color.RED else Color.RED
    fn = warlord_value_fn()
    assert fn(game, winner) == WIN_VALUE
    assert fn(game, loser) == -WIN_VALUE


def test_robber_pruning_considers_every_opponent():
    from catanatron.models.enums import ActionType
    from catanatron.players.warlord import warlord_prune

    colors = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]
    for seed in range(200):
        game = Game([RandomPlayer(c) for c in colors], seed=seed)
        while game.winning_color() is None and game.state.num_turns < 200:
            robber = [a for a in game.playable_actions if a.action_type == ActionType.MOVE_ROBBER]
            if robber and not game.state.is_initial_build_phase:
                me = game.state.current_color()
                kept = [a for a in warlord_prune(game) if a.action_type == ActionType.MOVE_ROBBER]
                assert kept, "must always leave at least one robber move"
                assert all(a in game.playable_actions for a in kept)
                victims = {a.value[1] for a in kept if a.value[1] is not None}
                assert me not in victims
                # every opponent that can legally be robbed stays available
                robbable = {a.value[1] for a in robber if a.value[1] is not None}
                robbable_off_my_tiles = set()
                my_nodes = game.state.buildings_by_color[me]
                my_tiles = {t for n in my_nodes["SETTLEMENT"] + my_nodes["CITY"]
                            for t in game.state.board.map.adjacent_tiles[n]}
                for a in robber:
                    if a.value[1] is not None and game.state.board.map.tiles[a.value[0]] not in my_tiles:
                        robbable_off_my_tiles.add(a.value[1])
                assert robbable_off_my_tiles <= victims <= robbable
                return
            game.play_tick()
    raise AssertionError("no robber decision found")
