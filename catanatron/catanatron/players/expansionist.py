from catanatron.models.player import Player
from catanatron.models.actions import ActionType
from catanatron.models.enums import SETTLEMENT, CITY, RESOURCES
from catanatron.state_functions import player_key

class EconomicExpansionistPlayer(Player):
    """
    A specialized player that focuses on maximizing early-game production 
    and resource diversity. It prioritizes building settlements on high-probability 
    resource tiles and expanding its reach.
    """

    def decide(self, game, playable_actions):
        if len(playable_actions) == 1:
            return playable_actions[0]

        # Categorize actions
        settlements = [a for a in playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
        cities = [a for a in playable_actions if a.action_type == ActionType.BUILD_CITY]
        roads = [a for a in playable_actions if a.action_type == ActionType.BUILD_ROAD]
        others = [a for a in playable_actions if a.action_type not in 
                  [ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY, ActionType.BUILD_ROAD]]

        # 1. Always upgrade to City if possible (best ROI for production)
        if cities:
            # Prefer cities on better tiles
            return self._best_production_action(game, cities)

        # 2. Build settlements to expand production
        if settlements:
            return self._best_production_action(game, settlements)

        # 3. Build roads to reach new settlement spots
        if roads:
            # This is a bit complex without full pathfinding, 
            # so we'll pick the road that leads to the best future settlement spot.
            return self._best_road_action(game, roads)

        # 4. Default to weighted random for other actions
        if others:
            # If we can buy a dev card, do it.
            dev_cards = [a for a in others if a.action_type == ActionType.BUY_DEVELOPMENT_CARD]
            if dev_cards:
                return dev_cards[0]
            
            return game.state.random.choice(others)

        return game.state.random.choice(playable_actions)

    def _get_node_production(self, game, node_id):
        """Calculates total 'dots' (probability) at a given node."""
        total_production = 0
        resources_at_node = set()
        
        adjacent_tiles = game.state.board.map.adjacent_tiles[node_id]
        for tile_coord in adjacent_tiles:
            tile = game.state.board.map.land_tiles.get(tile_coord)
            if tile and tile.number:
                # Number of dots (probability out of 36)
                dots = 6 - abs(7 - tile.number)
                total_production += dots
                resources_at_node.add(tile.resource)
        
        # Bonus for resource variety at this node
        variety_bonus = len(resources_at_node) * 2
        return total_production + variety_bonus

    def _best_production_action(self, game, actions):
        """Returns the action that builds at the node with the most production."""
        best_action = actions[0]
        max_prod = -1
        
        for action in actions:
            node_id = action.value
            prod = self._get_node_production(game, node_id)
            if prod > max_prod:
                max_prod = prod
                best_action = action
        return best_action

    def _best_road_action(self, game, actions):
        """Simple road heuristic: pick a road that is part of the longest road 
        or leads to a node with high production potential."""
        # For simplicity, we look at the two endpoints of the road (edge)
        # and pick the one that has better production potential for a future settlement.
        best_action = game.state.random.choice(actions)
        max_potential = -1
        
        for action in actions:
            v1, v2 = action.value # edge is a tuple of two node_ids
            # Potential is the production of the best endpoint that isn't already built
            potential = max(self._get_node_production(game, v1), self._get_node_production(game, v2))
            if potential > max_potential:
                max_potential = potential
                best_action = action
                
        return best_action
