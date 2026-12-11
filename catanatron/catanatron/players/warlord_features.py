"""Compact, fast state features for Warlord's learned value function.

Features are from the perspective of `color`; opponents are aggregated (leader /
mean) so the same model works for 2-4 players.
"""
from catanatron.features import reachability_features
from catanatron.models.enums import RESOURCES, SETTLEMENT, CITY, ROAD
from catanatron.models.map import number_probability
from catanatron.state_functions import (
    get_longest_road_length,
    get_played_dev_cards,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)


def production_by_resource(state, color, robber_tile):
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


FEATURE_NAMES = (
    ["my_vp", "my_public_vp"]
    + [f"my_prod_{r}" for r in RESOURCES]
    + ["my_prod", "my_variety", "my_settlements", "my_cities", "my_roads",
       "my_road_len", "my_has_road", "my_has_army", "my_knights", "my_devs"]
    + [f"my_hand_{r}" for r in RESOURCES]
    + ["my_hand", "my_over7", "my_buildable", "my_reach0", "my_reach1",
       "my_port_any", "my_port_matched_prod", "city_progress", "settle_progress",
       "my_settlements_left", "my_cities_left", "turn",
       "enemy_max_vp", "enemy_mean_vp", "vp_lead", "enemy_leader_prod",
       "enemy_mean_prod", "enemy_max_devs", "enemy_max_knights", "enemy_max_road_len",
       "enemy_mean_hand", "num_players", "my_turn", "robber_on_me"]
)


def extract_features(game, color):
    state = game.state
    ps = state.player_state
    board = state.board
    robber_tile = board.map.tiles[board.robber_coordinate]
    key = player_key(state, color)

    prod = production_by_resource(state, color, robber_tile)
    total_prod = sum(prod.values())
    buildings = state.buildings_by_color[color]
    hand = [ps[f"{key}_{r}_IN_HAND"] for r in RESOURCES]
    num_hand = sum(hand)
    num_buildable = len(board.buildable_node_ids(color))

    reach = reachability_features(game, color, 2)
    reach0 = sum(reach[f"P0_0_ROAD_REACHABLE_{r}"] for r in RESOURCES)
    reach1 = sum(reach[f"P0_1_ROAD_REACHABLE_{r}"] for r in RESOURCES)

    ports = board.get_player_port_resources(color)
    port_matched = sum(prod[r] for r in ports if r is not None)

    wheat, ore, sheep, brick, wood = (
        ps[f"{key}_WHEAT_IN_HAND"], ps[f"{key}_ORE_IN_HAND"], ps[f"{key}_SHEEP_IN_HAND"],
        ps[f"{key}_BRICK_IN_HAND"], ps[f"{key}_WOOD_IN_HAND"],
    )
    city_progress = (min(wheat, 2) + min(ore, 3)) / 5.0
    settle_progress = (min(wheat, 1) + min(sheep, 1) + min(brick, 1) + min(wood, 1)) / 4.0

    my_robbed = any(
        robber_tile in board.map.adjacent_tiles[n]
        for n in buildings[SETTLEMENT] + buildings[CITY]
    )

    enemies = [c for c in state.colors if c != color]
    e_vps, e_prods, e_devs, e_knights, e_roads, e_hands = [], [], [], [], [], []
    for e in enemies:
        ek = player_key(state, e)
        e_vps.append(ps[f"{ek}_VICTORY_POINTS"])
        e_prods.append(sum(production_by_resource(state, e, robber_tile).values()))
        e_devs.append(player_num_dev_cards(state, e))
        e_knights.append(get_played_dev_cards(state, e, "KNIGHT"))
        e_roads.append(get_longest_road_length(state, e))
        e_hands.append(player_num_resource_cards(state, e))
    leader = max(range(len(enemies)), key=lambda i: (e_vps[i], e_prods[i]))
    my_vp = ps[f"{key}_ACTUAL_VICTORY_POINTS"]
    n = len(enemies)

    return (
        [my_vp, ps[f"{key}_VICTORY_POINTS"]]
        + [prod[r] for r in RESOURCES]
        + [
            total_prod,
            sum(1 for v in prod.values() if v > 0),
            len(buildings[SETTLEMENT]),
            len(buildings[CITY]),
            15 - ps[f"{key}_ROADS_AVAILABLE"],
            get_longest_road_length(state, color),
            float(ps[f"{key}_HAS_ROAD"]),
            float(ps[f"{key}_HAS_ARMY"]),
            get_played_dev_cards(state, color, "KNIGHT"),
            player_num_dev_cards(state, color),
        ]
        + hand
        + [
            num_hand,
            float(num_hand > 7),
            num_buildable,
            reach0,
            reach1,
            float(None in ports),
            port_matched,
            city_progress,
            settle_progress,
            ps[f"{key}_SETTLEMENTS_AVAILABLE"],
            ps[f"{key}_CITIES_AVAILABLE"],
            state.num_turns / 100.0,
            max(e_vps),
            sum(e_vps) / n,
            my_vp - max(e_vps),
            e_prods[leader],
            sum(e_prods) / n,
            max(e_devs),
            max(e_knights),
            max(e_roads),
            sum(e_hands) / n,
            len(state.colors),
            float(state.current_color() == color),
            float(my_robbed),
        ]
    )
