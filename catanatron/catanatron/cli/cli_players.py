from collections import namedtuple

from rich.table import Table

from catanatron.models.player import Color, HumanPlayer, RandomPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.minimax import AlphaBetaPlayer, SameTurnAlphaBetaPlayer
from catanatron.players.search import VictoryPointPlayer
from catanatron.players.mcts import MCTSPlayer
from catanatron.players.heuristic_mcts import HeuristicMCTSPlayer
from catanatron.players.playouts import GreedyPlayoutsPlayer
from catanatron.players.smart_iterative import SmartIterativePlayer
from catanatron.players.elite_iterative import EliteIterativePlayer
from catanatron.players.warlord import WarlordPlayer


# Player must have a CODE, NAME, DESCRIPTION, CLASS.
CliPlayer = namedtuple("CliPlayer", ["code", "name", "description", "import_fn"])
CLI_PLAYERS = [
    CliPlayer(
        "H", "HumanPlayer", "Human player, uses input() to get action.", HumanPlayer
    ),
    CliPlayer("R", "RandomPlayer", "Chooses actions at random.", RandomPlayer),
    CliPlayer(
        "W",
        "WeightedRandomPlayer",
        "Like RandomPlayer, but favors buying cities, settlements, and dev cards when possible.",
        WeightedRandomPlayer,
    ),
    CliPlayer(
        "VP",
        "VictoryPointPlayer",
        "Chooses randomly from actions that increase victory points immediately if possible, else at random.",
        VictoryPointPlayer,
    ),
    CliPlayer(
        "G",
        "GreedyPlayoutsPlayer",
        "For each action, will play N random 'playouts'. "
        + "Takes the action that led to best winning percent. "
        + "First param is NUM_PLAYOUTS",
        GreedyPlayoutsPlayer,
    ),
    CliPlayer(
        "M",
        "MCTSPlayer",
        "Decides according to the MCTS algorithm. First param is NUM_SIMULATIONS.",
        MCTSPlayer,
    ),
    CliPlayer(
        "F",
        "ValueFunctionPlayer",
        "Chooses the action that leads to the most immediate reward, based on a hand-crafted value function.",
        ValueFunctionPlayer,
    ),
    CliPlayer(
        "AB",
        "AlphaBetaPlayer",
        "Implements alpha-beta algorithm. That is, looks ahead a couple "
        + "levels deep evaluating leafs with hand-crafted value function. "
        + "Params are DEPTH, PRUNNING",
        AlphaBetaPlayer,
    ),
    CliPlayer(
        "SAB",
        "SameTurnAlphaBetaPlayer",
        "AlphaBeta but searches only within turn",
        SameTurnAlphaBetaPlayer,
    ),
    CliPlayer(
        "HM",
        "HeuristicMCTSPlayer",
        "MCTS with a heuristic playout function that favors building settlements, cities, and dev cards instead of pure randomness. First param is NUM_SIMULATIONS.",
        HeuristicMCTSPlayer,
    ),
    CliPlayer(
        "SI",
        "SmartIterativePlayer",
        "Uses Iterative Deepening ExpectiMax with a finely-tuned value function to search as deeply as possible within a time budget. First param is TIME_BUDGET_SECS (default 1.5).",
        SmartIterativePlayer,
    ),
    CliPlayer(
        "EI",
        "EliteIterativePlayer",
        "Improved SmartIterativePlayer with smarter root move ordering and adaptive time budgeting. First param is TIME_BUDGET_SECS (default 1.9).",
        EliteIterativePlayer,
    ),
    CliPlayer(
        "WL",
        "WarlordPlayer",
        "Own-turn expectimax planner with a plan-aware, leader-targeting value function. Params: TIME_BUDGET_SECS (default 1.5), BEAM (default 6), MAX_DEPTH (default 6).",
        WarlordPlayer,
    ),
]


def parse_cli_string(player_string):
    players = []
    player_keys = player_string.split(",")
    colors = [c for c in Color]
    for i, key in enumerate(player_keys):
        parts = key.split(":")
        code = parts[0]
        for cli_player in CLI_PLAYERS:
            if cli_player.code == code:
                params = [colors[i]] + parts[1:]
                player = cli_player.import_fn(*params)
                players.append(player)
                break
    return players


def register_cli_player(code, player_class):
    CLI_PLAYERS.append(
        CliPlayer(
            code,
            player_class.__name__,
            player_class.__doc__,
            player_class,
        ),
    )


CUSTOM_ACCUMULATORS = []


def register_cli_accumulator(accumulator_class):
    CUSTOM_ACCUMULATORS.append(accumulator_class)


def player_help_table():
    table = Table(title="Player Legend")
    table.add_column("CODE", justify="center", style="cyan", no_wrap=True)
    table.add_column("PLAYER")
    table.add_column("DESCRIPTION")
    for player in CLI_PLAYERS:
        table.add_row(player.code, player.name, player.description)
    return table
