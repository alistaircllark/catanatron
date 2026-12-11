//! Warlord own-turn expectimax search and value function.
//!
//! Mirrors Python `WarlordPlayer` (`catanatron/catanatron/players/warlord.py`),
//! with exact chance semantics:
//! - Dice rolls enumerate the 11 sums `2..=12` weighted by their true probabilities (`1..6..1 / 36`).
//! - Development-card purchases take an expectation over all cards unseen from the buyer's
//!   perspective (remaining deck plus unplayed opponent development cards).
//! - Robber steals weight each resource by its count in the victim's hand.

use std::time::{Duration, Instant};

use catanatron_core::{
    actual_victory_points, apply_checked_with_context, apply_outcome_checked_with_context,
    building_belongs_to, building_owner, building_production, edge_endpoints_on,
    enumerate_outcomes, generate_actions_with_context, land_tile_nodes_on, Action, ChanceKind,
    DevelopmentCard, EdgeId, GameContext, MapKind, Outcome, Phase, PlayerId, Position, Resource,
    Status, TileId, WeightedOutcome, BASE_NODE_COUNT, MAX_PLAYERS,
};

pub const WIN_VALUE: f64 = 1e18;
pub const WARLORD_DEFAULT_BEAM: usize = 6;
pub const WARLORD_DEFAULT_MAX_DEPTH: u8 = 6;

const DICE_SUM_OUTCOMES: [(u8, u8, u16); 11] = [
    (1, 1, 1), // 2
    (1, 2, 2), // 3
    (1, 3, 3), // 4
    (1, 4, 4), // 5
    (1, 5, 5), // 6
    (1, 6, 6), // 7
    (2, 6, 5), // 8
    (3, 6, 4), // 9
    (4, 6, 3), // 10
    (5, 6, 2), // 11
    (6, 6, 1), // 12
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarlordWeights {
    pub vps: f64,
    pub enemy_max_vps: f64,
    pub production: f64,
    pub variety: f64,
    pub enemy_production: f64,
    pub enemy_threat_slope: f64,
    pub num_tiles: f64,
    pub reachable_production_0: f64,
    pub reachable_production_1: f64,
    pub buildable_nodes: f64,
    pub longest_road: f64,
    pub hand_synergy: f64,
    pub city_progress: f64,
    pub settlement_progress: f64,
    pub road_progress: f64,
    pub dev_progress: f64,
    pub hand_resources: f64,
    pub discard_penalty: f64,
    pub hand_devs: f64,
    pub army_size: f64,
    pub count_hidden_vps: bool,
}

pub const WARLORD_WEIGHTS: WarlordWeights = WarlordWeights {
    vps: 3e14,
    enemy_max_vps: -2e13,
    production: 1e8,
    variety: 1e8 * 4.0 * 2.778 / 100.0,
    enemy_production: -1e8,
    enemy_threat_slope: 0.3,
    num_tiles: 3.0,
    reachable_production_0: 2.0,
    reachable_production_1: 1e4,
    buildable_nodes: 1e3,
    longest_road: 12.0,
    hand_synergy: 1e2,
    city_progress: 6e4,
    settlement_progress: 4e4,
    road_progress: 5e3,
    dev_progress: 3e3,
    hand_resources: 2.5,
    discard_penalty: -3.0,
    hand_devs: 3e4,
    army_size: 1e4,
    count_hidden_vps: false,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarlordTerms {
    pub terminal: bool,
    pub vps: f64,
    pub enemy_max_vps: f64,
    pub production: f64,
    pub variety: f64,
    pub enemy_production: f64,
    pub reachable_production_0: f64,
    pub reachable_production_1: f64,
    pub buildable_nodes: f64,
    pub num_tiles: f64,
    pub hand_synergy: f64,
    pub plan_value: f64,
    pub hand_resources: f64,
    pub discard_penalty: f64,
    pub longest_road: f64,
    pub hand_devs: f64,
    pub army_size: f64,
    pub total: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarlordConfig {
    pub budget: Duration,
    pub beam: usize,
    pub max_depth: u8,
}

impl Default for WarlordConfig {
    fn default() -> Self {
        Self {
            budget: Duration::from_millis(20),
            beam: WARLORD_DEFAULT_BEAM,
            max_depth: WARLORD_DEFAULT_MAX_DEPTH,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WarlordStats {
    pub completed_depth: u8,
    pub attempted_depth: u8,
    pub nodes: u64,
    pub leaf_evals: u64,
    pub chance_children: u64,
    pub elapsed: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarlordResult {
    pub action: Option<Action>,
    pub value: f64,
    pub stats: WarlordStats,
}

#[inline]
fn number_probability(number: u8) -> f64 {
    f64::from(6_i16 - (7_i16 - i16::from(number)).abs()) / 36.0
}

#[inline]
pub fn winning_player(position: &Position) -> Option<PlayerId> {
    let mut winner = None;
    for raw in 0..position.player_count {
        let candidate = PlayerId::new(raw).expect("active player");
        if actual_victory_points(position, candidate) >= 10 {
            winner = Some(candidate);
        }
    }
    winner
}

#[inline]
pub fn visible_victory_points(position: &Position, player: PlayerId) -> u8 {
    actual_victory_points(position, player)
        - position.players[usize::from(player.get())].dev[DevelopmentCard::VictoryPoint.index()]
}

pub fn warlord_value(context: &GameContext, position: &Position, player: PlayerId) -> f64 {
    warlord_value_with_weights(context, position, player, &WARLORD_WEIGHTS)
}

pub fn warlord_value_with_weights(
    context: &GameContext,
    position: &Position,
    player: PlayerId,
    weights: &WarlordWeights,
) -> f64 {
    warlord_value_terms(context, position, player, weights).total
}

pub fn warlord_value_terms(
    context: &GameContext,
    position: &Position,
    player: PlayerId,
    weights: &WarlordWeights,
) -> WarlordTerms {
    if let Some(winner) = winning_player(position) {
        let total = if winner == player {
            WIN_VALUE
        } else {
            -WIN_VALUE
        };
        return WarlordTerms {
            terminal: true,
            vps: 0.0,
            enemy_max_vps: 0.0,
            production: 0.0,
            variety: 0.0,
            enemy_production: 0.0,
            reachable_production_0: 0.0,
            reachable_production_1: 0.0,
            buildable_nodes: 0.0,
            num_tiles: 0.0,
            hand_synergy: 0.0,
            plan_value: 0.0,
            hand_resources: 0.0,
            discard_penalty: 0.0,
            longest_road: 0.0,
            hand_devs: 0.0,
            army_size: 0.0,
            total,
        };
    }

    let me = usize::from(player.get());
    let map = position.map;
    let tile_count = map.land_tile_count();
    let node_count = map.node_count();
    let edge_count = map.edge_count();

    let mut prod = [[0.0_f64; 5]; MAX_PLAYERS];
    let mut node_total_prob = [0.0_f64; BASE_NODE_COUNT];
    let mut owned_tiles_mask = 0_u32;

    for raw_tile in 0..tile_count as u8 {
        let tile = TileId::new(raw_tile).expect("active tile");
        let assignment = context.layout.tile(tile);
        let prob = assignment.number.map_or(0.0, number_probability);
        let is_robbed = raw_tile == position.robber;
        let nodes = land_tile_nodes_on(map, tile).expect("active tile");
        for node in nodes {
            let n = usize::from(node.get());
            if assignment.resource.is_some() {
                node_total_prob[n] += prob;
            }
            let building = position.buildings[n];
            if let Some(owner) = building_owner(building) {
                if owner == player {
                    owned_tiles_mask |= 1_u32 << raw_tile;
                }
                if !is_robbed {
                    if let Some(resource) = assignment.resource {
                        prod[usize::from(owner.get())][resource.index()] +=
                            f64::from(building_production(building)) * prob;
                    }
                }
            }
        }
    }

    // --- our economy
    let my_prod: f64 = prod[me].iter().sum();
    let variety = prod[me].iter().filter(|&&v| v > 0.0).count() as f64;

    // --- opponents: production weighted by threat (visible VPs)
    let mut enemy_production = 0.0_f64;
    let mut enemy_max_vps = 0_u8;
    let mut enemy_count = 0_u8;
    for raw in 0..position.player_count {
        if raw == player.get() {
            continue;
        }
        enemy_count += 1;
        let enemy = PlayerId::new(raw).expect("active player");
        let evps = visible_victory_points(position, enemy);
        enemy_max_vps = enemy_max_vps.max(evps);
        let eprod: f64 = prod[usize::from(raw)].iter().sum();
        enemy_production += eprod * (1.0 + weights.enemy_threat_slope * f64::from(evps));
    }
    enemy_production /= f64::from(enemy_count.max(1));

    // --- expansion potential (reachability levels 0 and 1 for evaluating player only)
    let my_road_code = player.get() + 1;
    let my_settlement_code = player.get() + 1;
    let mut occupied_mask = 0_u64;
    let mut my_buildings_mask = 0_u64;
    let mut enemy_buildings_mask = 0_u64;
    let mut has_settlement = false;

    for (n, &b) in position.buildings.iter().enumerate().take(node_count) {
        if b != 0 {
            let bit = 1_u64 << n;
            occupied_mask |= bit;
            if building_belongs_to(b, player) {
                my_buildings_mask |= bit;
                if b == my_settlement_code {
                    has_settlement = true;
                }
            } else {
                enemy_buildings_mask |= bit;
            }
        }
    }

    let mut blocked_by_distance = occupied_mask;
    let mut my_road_endpoints = 0_u64;
    for raw_edge in 0..edge_count as u8 {
        let edge = EdgeId::new(raw_edge).expect("active edge");
        let (a, b) = edge_endpoints_on(map, edge).expect("active edge");
        let bit_a = 1_u64 << a.get();
        let bit_b = 1_u64 << b.get();
        if occupied_mask & bit_a != 0 {
            blocked_by_distance |= bit_b;
        }
        if occupied_mask & bit_b != 0 {
            blocked_by_distance |= bit_a;
        }
        if position.roads[usize::from(raw_edge)] == my_road_code {
            my_road_endpoints |= bit_a | bit_b;
        }
    }

    let board_buildable_mask = map.active_node_mask() & !blocked_by_distance;
    let zero_mask = (my_buildings_mask | my_road_endpoints) & !enemy_buildings_mask;
    let owned_or_buildable_mask = my_buildings_mask | board_buildable_mask;
    let num_buildable = (zero_mask & board_buildable_mask).count_ones();

    let mut level1_mask = zero_mask;
    for raw_edge in 0..edge_count as u8 {
        let road = position.roads[usize::from(raw_edge)];
        if road == 0 || road == my_road_code {
            let edge = EdgeId::new(raw_edge).expect("active edge");
            let (a, b) = edge_endpoints_on(map, edge).expect("active edge");
            let bit_a = 1_u64 << a.get();
            let bit_b = 1_u64 << b.get();
            if zero_mask & bit_a != 0 {
                level1_mask |= bit_b;
            }
            if zero_mask & bit_b != 0 {
                level1_mask |= bit_a;
            }
        }
    }

    let reach0 = sum_node_probs(owned_or_buildable_mask & zero_mask, &node_total_prob);
    let reach1 = sum_node_probs(owned_or_buildable_mask & level1_mask, &node_total_prob);

    // --- hand
    let ps = &position.players[me];
    let wood = ps.hand[Resource::Wood.index()];
    let brick = ps.hand[Resource::Brick.index()];
    let sheep = ps.hand[Resource::Sheep.index()];
    let wheat = ps.hand[Resource::Wheat.index()];
    let ore = ps.hand[Resource::Ore.index()];

    let distance_to_city = f64::from(2_u8.saturating_sub(wheat) + 3_u8.saturating_sub(ore)) / 5.0;
    let distance_to_settlement = f64::from(
        1_u8.saturating_sub(wheat)
            + 1_u8.saturating_sub(sheep)
            + 1_u8.saturating_sub(brick)
            + 1_u8.saturating_sub(wood),
    ) / 4.0;
    let hand_synergy = (2.0 - distance_to_city - distance_to_settlement) / 2.0;

    let can_city = has_settlement && ps.pieces[2] > 0;
    let can_settle = num_buildable > 0 && ps.pieces[1] > 0;
    let mut plan_value = 0.0_f64;
    if can_city {
        plan_value += weights.city_progress * f64::from(wheat.min(2) + ore.min(3)) / 5.0;
    }
    if can_settle {
        plan_value += weights.settlement_progress
            * f64::from(wheat.min(1) + sheep.min(1) + brick.min(1) + wood.min(1))
            / 4.0;
    } else if ps.pieces[0] > 0 {
        plan_value += weights.road_progress * f64::from(wood.min(1) + brick.min(1)) / 2.0;
    }
    plan_value += weights.dev_progress * f64::from(ore.min(1) + wheat.min(1) + sheep.min(1)) / 3.0;

    let num_in_hand: u16 = ps.hand.iter().map(|&c| u16::from(c)).sum();
    let discard_penalty = if num_in_hand > 7 {
        weights.discard_penalty
    } else {
        0.0
    };

    let my_vps = if weights.count_hidden_vps {
        actual_victory_points(position, player)
    } else {
        visible_victory_points(position, player)
    };
    let longest_road_factor = if num_buildable == 0 {
        weights.longest_road
    } else {
        0.1
    };
    let num_devs: u16 = ps.dev.iter().map(|&c| u16::from(c)).sum();

    let t_vps = f64::from(my_vps) * weights.vps;
    let t_enemy_max_vps = f64::from(enemy_max_vps) * weights.enemy_max_vps;
    let t_production = my_prod * weights.production;
    let t_variety = variety * weights.variety;
    let t_enemy_production = enemy_production * weights.enemy_production;
    let t_reach0 = reach0 * weights.reachable_production_0;
    let t_reach1 = reach1 * weights.reachable_production_1;
    let t_buildable = f64::from(num_buildable) * weights.buildable_nodes;
    let t_num_tiles = f64::from(owned_tiles_mask.count_ones()) * weights.num_tiles;
    let t_hand_synergy = hand_synergy * weights.hand_synergy;
    let t_hand_resources = f64::from(num_in_hand) * weights.hand_resources;
    let t_longest_road = f64::from(position.longest_road_lengths[me]) * longest_road_factor;
    let t_hand_devs = f64::from(num_devs) * weights.hand_devs;
    let t_army_size = f64::from(ps.played_knights) * weights.army_size;

    let total = t_vps
        + t_enemy_max_vps
        + t_production
        + t_variety
        + t_enemy_production
        + t_reach0
        + t_reach1
        + t_buildable
        + t_num_tiles
        + t_hand_synergy
        + plan_value
        + t_hand_resources
        + discard_penalty
        + t_longest_road
        + t_hand_devs
        + t_army_size;

    WarlordTerms {
        terminal: false,
        vps: t_vps,
        enemy_max_vps: t_enemy_max_vps,
        production: t_production,
        variety: t_variety,
        enemy_production: t_enemy_production,
        reachable_production_0: t_reach0,
        reachable_production_1: t_reach1,
        buildable_nodes: t_buildable,
        num_tiles: t_num_tiles,
        hand_synergy: t_hand_synergy,
        plan_value,
        hand_resources: t_hand_resources,
        discard_penalty,
        longest_road: t_longest_road,
        hand_devs: t_hand_devs,
        army_size: t_army_size,
        total,
    }
}

#[inline]
fn sum_node_probs(mut mask: u64, node_total_prob: &[f64; BASE_NODE_COUNT]) -> f64 {
    let mut sum = 0.0;
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        sum += node_total_prob[bit];
        mask &= mask - 1;
    }
    sum
}

/// Mirrors `warlord_prune`:
/// - For robber moves, keeps every move blocking at least one opponent and not the acting player
///   (falling back to the full menu if none qualify).
/// - For initial settlement placement, prunes 1-tile coastal vertices (matching `list_prunned_actions`).
/// - Maritime trades are already emitted at the player's best port rate by `generate_actions_with_context`.
pub fn warlord_prune(context: &GameContext, position: &Position, out: &mut Vec<Action>) {
    generate_actions_with_context(position, context, out);
    if out.len() <= 1 {
        return;
    }

    if matches!(position.phase, Phase::Robber { .. }) {
        let me = position.actor;
        let map = position.map;
        let mut my_tiles = 0_u32;
        let mut enemy_tiles = 0_u32;
        for raw_tile in 0..map.land_tile_count() as u8 {
            let tile = TileId::new(raw_tile).expect("active tile");
            for node in land_tile_nodes_on(map, tile).expect("active tile") {
                if let Some(owner) = building_owner(position.buildings[usize::from(node.get())]) {
                    if owner == me {
                        my_tiles |= 1_u32 << raw_tile;
                    } else {
                        enemy_tiles |= 1_u32 << raw_tile;
                    }
                }
            }
        }
        let target_tiles = enemy_tiles & !my_tiles;
        let has_target_move = out.iter().any(|action| {
            matches!(
                action,
                Action::MoveRobber { tile, .. } if target_tiles & (1_u32 << tile.get()) != 0
            )
        });
        if has_target_move {
            out.retain(|action| match action {
                Action::MoveRobber { tile, .. } => target_tiles & (1_u32 << tile.get()) != 0,
                _ => true,
            });
        }
        return;
    }

    if matches!(position.phase, Phase::SetupSettlement { .. }) {
        let adj = adjacent_tile_counts(position.map);
        let has_multi_tile = out.iter().any(|action| {
            matches!(
                action,
                Action::BuildSettlement(node) if adj[usize::from(node.get())] != 1
            )
        });
        if has_multi_tile {
            out.retain(|action| match action {
                Action::BuildSettlement(node) => adj[usize::from(node.get())] != 1,
                _ => true,
            });
        }
    }
}

fn adjacent_tile_counts(map: MapKind) -> [u8; BASE_NODE_COUNT] {
    let mut counts = [0_u8; BASE_NODE_COUNT];
    for raw_tile in 0..map.land_tile_count() as u8 {
        let tile = TileId::new(raw_tile).expect("active tile");
        for node in land_tile_nodes_on(map, tile).expect("active tile") {
            counts[usize::from(node.get())] += 1;
        }
    }
    counts
}

#[derive(Debug)]
struct Timeout;

pub fn warlord_search(
    context: &GameContext,
    root: &Position,
    config: WarlordConfig,
) -> WarlordResult {
    let mut root_actions = Vec::with_capacity(64);
    warlord_prune(context, root, &mut root_actions);
    warlord_search_candidates(context, root, &root_actions, config)
}

/// Runs Warlord's own-turn iterative-deepening expectimax search restricted to `candidates`
/// at the root (inner nodes still expand `warlord_prune`).
pub fn warlord_search_candidates(
    context: &GameContext,
    root: &Position,
    candidates: &[Action],
    config: WarlordConfig,
) -> WarlordResult {
    let mut leaf = |ctx: &GameContext, pos: &Position, player: PlayerId| {
        warlord_value(ctx, pos, player)
    };
    warlord_search_candidates_with_leaf(context, root, candidates, config, true, &mut leaf)
}

/// Runs Warlord's own-turn expectimax search using a caller-supplied leaf value function.
///
/// When `use_deadline` is `false`, `config.budget` is ignored and search deterministically
/// completes through `config.max_depth`.
pub fn warlord_search_with_leaf<F>(
    context: &GameContext,
    root: &Position,
    config: WarlordConfig,
    use_deadline: bool,
    leaf: &mut F,
) -> WarlordResult
where
    F: FnMut(&GameContext, &Position, PlayerId) -> f64,
{
    let mut root_actions = Vec::with_capacity(64);
    warlord_prune(context, root, &mut root_actions);
    warlord_search_candidates_with_leaf(context, root, &root_actions, config, use_deadline, leaf)
}

/// Runs Warlord's own-turn expectimax search restricted to `candidates` at the root
/// (inner nodes still expand `warlord_prune` and apply `config.beam`), using a
/// caller-supplied leaf value function.
///
/// When `use_deadline` is `false`, `config.budget` is ignored and search deterministically
/// completes through `config.max_depth`.
pub fn warlord_search_candidates_with_leaf<F>(
    context: &GameContext,
    root: &Position,
    candidates: &[Action],
    config: WarlordConfig,
    use_deadline: bool,
    leaf: &mut F,
) -> WarlordResult
where
    F: FnMut(&GameContext, &Position, PlayerId) -> f64,
{
    let started = Instant::now();
    let root_player = root.actor;

    if candidates.is_empty() {
        return WarlordResult {
            action: None,
            value: leaf(context, root, root_player),
            stats: WarlordStats {
                elapsed: started.elapsed(),
                ..WarlordStats::default()
            },
        };
    }
    if candidates.len() == 1 {
        return WarlordResult {
            action: Some(candidates[0]),
            value: leaf(context, root, root_player),
            stats: WarlordStats {
                completed_depth: 1,
                attempted_depth: 1,
                elapsed: started.elapsed(),
                ..WarlordStats::default()
            },
        };
    }

    let max_depth = config.max_depth.max(1);
    let beam = config.beam.max(1);
    let deadline = if use_deadline {
        Some(started + config.budget)
    } else {
        None
    };
    let mut stats = WarlordStats::default();
    let mut outcomes = Vec::with_capacity(16);

    // Depth 1 always completes (no timeout check) so we never fall back to an arbitrary move.
    stats.attempted_depth = 1;
    let mut scored: Vec<(f64, Action)> = Vec::with_capacity(candidates.len());
    for &action in candidates {
        let score = q_value_inner(
            context,
            root,
            action,
            1,
            root_player,
            beam,
            None,
            &mut stats,
            &mut outcomes,
            leaf,
        )
        .expect("depth 1 has no deadline");
        scored.push((score, action));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best_action = scored[0].1;
    let mut best_value = scored[0].0;
    stats.completed_depth = 1;
    let mut ordered: Vec<Action> = scored.iter().map(|&(_, action)| action).collect();

    for depth in 2..=max_depth {
        if let Some(limit) = deadline {
            if Instant::now() >= limit {
                break;
            }
        }
        stats.attempted_depth = depth;
        scored.clear();
        let mut timed_out = false;
        for &action in &ordered {
            match q_value_inner(
                context,
                root,
                action,
                depth,
                root_player,
                beam,
                deadline,
                &mut stats,
                &mut outcomes,
                leaf,
            ) {
                Ok(score) => scored.push((score, action)),
                Err(Timeout) => {
                    timed_out = true;
                    break;
                }
            }
        }
        if timed_out {
            break;
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        best_action = scored[0].1;
        best_value = scored[0].0;
        stats.completed_depth = depth;
        ordered.clear();
        ordered.extend(scored.iter().map(|&(_, action)| action));
    }

    stats.elapsed = started.elapsed();
    WarlordResult {
        action: Some(best_action),
        value: best_value,
        stats,
    }
}

/// Evaluates Warlord's expectimax Q-value for `action` at `depth` (no deadline) using a
/// caller-supplied leaf value function.
#[allow(clippy::too_many_arguments)]
pub fn warlord_q_value_with_leaf<F>(
    context: &GameContext,
    position: &Position,
    action: Action,
    depth: u8,
    root_player: PlayerId,
    beam: usize,
    stats: &mut WarlordStats,
    outcomes: &mut Vec<WeightedOutcome>,
    leaf: &mut F,
) -> f64
where
    F: FnMut(&GameContext, &Position, PlayerId) -> f64,
{
    q_value_inner(
        context,
        position,
        action,
        depth.max(1),
        root_player,
        beam.max(1),
        None,
        stats,
        outcomes,
        leaf,
    )
    .expect("no deadline cannot time out")
}

/// Expands `action` into `(probability, after_state)` pairs using Warlord's exact chance
/// semantics (11 dice sums, victim-hand theft weights, unseen dev-card pool).
pub fn warlord_after_states(
    context: &GameContext,
    position: &Position,
    action: Action,
    out: &mut Vec<(f64, Position)>,
) {
    out.clear();
    let mut child = *position;
    let actor = child.actor;
    let transition = apply_checked_with_context(&mut child, context, actor, action)
        .expect("generated action must apply");
    if transition.status != Status::Chance {
        out.push((1.0, child));
        return;
    }

    let Phase::Chance { actor, kind } = child.phase else {
        unreachable!("Status::Chance implies Phase::Chance");
    };

    match kind {
        ChanceKind::Dice => {
            for (first, second, weight) in DICE_SUM_OUTCOMES {
                let mut outcome_child = child;
                apply_outcome_checked_with_context(
                    &mut outcome_child,
                    context,
                    Outcome::Dice { first, second },
                )
                .expect("dice sum outcome must apply");
                out.push((f64::from(weight) / 36.0, outcome_child));
            }
        }
        ChanceKind::Theft { .. } => {
            let mut outcomes = Vec::with_capacity(8);
            let total_weight = enumerate_outcomes(&child, &mut outcomes);
            let denom = f64::from(total_weight.max(1));
            for entry in &outcomes {
                if let Outcome::StolenResource(resource) = entry.outcome {
                    let mut outcome_child = child;
                    apply_outcome_checked_with_context(
                        &mut outcome_child,
                        context,
                        Outcome::StolenResource(resource),
                    )
                    .expect("theft outcome must apply");
                    out.push((f64::from(entry.weight) / denom, outcome_child));
                }
            }
        }
        ChanceKind::DevelopmentCard => {
            let mut unseen = [0_u16; 5];
            for card in DevelopmentCard::ALL {
                let idx = card.index();
                let mut c = u16::from(child.dev_bank[idx]);
                for raw in 0..child.player_count {
                    if raw != actor.get() {
                        c += u16::from(child.players[usize::from(raw)].dev[idx]);
                    }
                }
                unseen[idx] = c;
            }
            let total_weight: u16 = unseen.iter().sum();
            let denom = f64::from(total_weight.max(1));
            for card in DevelopmentCard::ALL {
                let weight = unseen[card.index()];
                if weight == 0 {
                    continue;
                }
                let outcome_child = apply_hypothetical_dev_draw(&child, context, actor, card);
                out.push((f64::from(weight) / denom, outcome_child));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn q_value(
    context: &GameContext,
    position: &Position,
    action: Action,
    depth: u8,
    root_player: PlayerId,
    beam: usize,
    deadline: Option<Instant>,
    stats: &mut WarlordStats,
    outcomes: &mut Vec<WeightedOutcome>,
) -> Result<f64, Timeout> {
    let mut leaf = |ctx: &GameContext, pos: &Position, player: PlayerId| {
        warlord_value(ctx, pos, player)
    };
    q_value_inner(
        context,
        position,
        action,
        depth,
        root_player,
        beam,
        deadline,
        stats,
        outcomes,
        &mut leaf,
    )
}

#[allow(clippy::too_many_arguments)]
fn q_value_inner<F>(
    context: &GameContext,
    position: &Position,
    action: Action,
    depth: u8,
    root_player: PlayerId,
    beam: usize,
    deadline: Option<Instant>,
    stats: &mut WarlordStats,
    outcomes: &mut Vec<WeightedOutcome>,
    leaf: &mut F,
) -> Result<f64, Timeout>
where
    F: FnMut(&GameContext, &Position, PlayerId) -> f64,
{
    let mut child = *position;
    let actor = child.actor;
    let transition = apply_checked_with_context(&mut child, context, actor, action)
        .expect("generated action must apply");
    if transition.status != Status::Chance {
        return v_value_inner(
            context,
            &child,
            depth - 1,
            root_player,
            beam,
            deadline,
            stats,
            outcomes,
            leaf,
        );
    }

    let Phase::Chance { actor, kind } = child.phase else {
        unreachable!("Status::Chance implies Phase::Chance");
    };

    match kind {
        ChanceKind::Dice => {
            let mut total = 0.0_f64;
            for (first, second, weight) in DICE_SUM_OUTCOMES {
                let mut outcome_child = child;
                apply_outcome_checked_with_context(
                    &mut outcome_child,
                    context,
                    Outcome::Dice { first, second },
                )
                .expect("dice sum outcome must apply");
                stats.chance_children += 1;
                let value = v_value_inner(
                    context,
                    &outcome_child,
                    depth - 1,
                    root_player,
                    beam,
                    deadline,
                    stats,
                    outcomes,
                    leaf,
                )?;
                total += (f64::from(weight) / 36.0) * value;
            }
            Ok(total)
        }
        ChanceKind::Theft { .. } => {
            // Copy outcomes to a small stack buffer because recursion reuses `outcomes`.
            let total_weight = enumerate_outcomes(&child, outcomes);
            let mut entries = [(Resource::Wood, 0_u16); 5];
            let mut count = 0_usize;
            for entry in outcomes.iter() {
                if let Outcome::StolenResource(res) = entry.outcome {
                    entries[count] = (res, entry.weight);
                    count += 1;
                }
            }
            let denom = f64::from(total_weight.max(1));
            let mut total = 0.0_f64;
            for &(resource, weight) in &entries[..count] {
                let mut outcome_child = child;
                apply_outcome_checked_with_context(
                    &mut outcome_child,
                    context,
                    Outcome::StolenResource(resource),
                )
                .expect("theft outcome must apply");
                stats.chance_children += 1;
                let value = v_value_inner(
                    context,
                    &outcome_child,
                    depth - 1,
                    root_player,
                    beam,
                    deadline,
                    stats,
                    outcomes,
                    leaf,
                )?;
                total += (f64::from(weight) / denom) * value;
            }
            Ok(total)
        }
        ChanceKind::DevelopmentCard => {
            // Expectation over all face-down cards unseen from the buyer's perspective:
            // remaining dev bank plus unplayed development cards held by opponents.
            let mut unseen = [0_u16; 5];
            for card in DevelopmentCard::ALL {
                let idx = card.index();
                let mut c = u16::from(child.dev_bank[idx]);
                for raw in 0..child.player_count {
                    if raw != actor.get() {
                        c += u16::from(child.players[usize::from(raw)].dev[idx]);
                    }
                }
                unseen[idx] = c;
            }
            let total_weight: u16 = unseen.iter().sum();
            let denom = f64::from(total_weight.max(1));
            let mut total = 0.0_f64;
            for card in DevelopmentCard::ALL {
                let weight = unseen[card.index()];
                if weight == 0 {
                    continue;
                }
                let outcome_child = apply_hypothetical_dev_draw(&child, context, actor, card);
                stats.chance_children += 1;
                let value = v_value_inner(
                    context,
                    &outcome_child,
                    depth - 1,
                    root_player,
                    beam,
                    deadline,
                    stats,
                    outcomes,
                    leaf,
                )?;
                total += (f64::from(weight) / denom) * value;
            }
            Ok(total)
        }
    }
}

/// Applies a hypothetical draw of `card` from the buyer's unseen dev-card pool.
///
/// If `card` is still present in `dev_bank`, applies the standard checked core outcome.
/// Otherwise (when all remaining copies of `card` sit face-down in opponent hands), swaps
/// one copy from an opponent with a card in `dev_bank` before applying the draw so total
/// unseen counts remain consistent on multi-buy turns without peeking at the deck.
fn apply_hypothetical_dev_draw(
    position: &Position,
    context: &GameContext,
    buyer: PlayerId,
    card: DevelopmentCard,
) -> Position {
    let mut next = *position;
    if next.dev_bank[card.index()] > 0 {
        apply_outcome_checked_with_context(&mut next, context, Outcome::DevelopmentCard(card))
            .expect("available dev card must apply");
        return next;
    }

    // Prefer swapping out a non-VP card from dev_bank so we never create a spurious enemy win.
    let bank_card = DevelopmentCard::ALL
        .into_iter()
        .find(|&c| c != DevelopmentCard::VictoryPoint && next.dev_bank[c.index()] > 0)
        .or_else(|| {
            DevelopmentCard::ALL
                .into_iter()
                .find(|&c| next.dev_bank[c.index()] > 0)
        })
        .expect("buy dev card requires non-empty dev_bank");

    let swap_enemy = (0..next.player_count).find(|&raw| {
        if raw == buyer.get() || next.players[usize::from(raw)].dev[card.index()] == 0 {
            return false;
        }
        if bank_card == DevelopmentCard::VictoryPoint {
            let enemy = PlayerId::new(raw).expect("active player");
            actual_victory_points(&next, enemy) < 9
        } else {
            true
        }
    });

    if let Some(enemy_raw) = swap_enemy {
        next.players[usize::from(enemy_raw)].dev[card.index()] -= 1;
        next.players[usize::from(enemy_raw)].dev[bank_card.index()] += 1;
        next.dev_bank[bank_card.index()] -= 1;
        next.dev_bank[card.index()] += 1;
        apply_outcome_checked_with_context(&mut next, context, Outcome::DevelopmentCard(card))
            .expect("swapped dev card must apply");
        return next;
    }

    // Degenerate fallback: only VP cards remain in dev_bank and every opponent holding `card`
    // is already at 9 actual VPs. Resolve the buyer's draw directly without mutating enemy VPs.
    next.dev_bank[bank_card.index()] -= 1;
    next.players[usize::from(buyer.get())].dev[card.index()] += 1;
    next.phase = if actual_victory_points(&next, buyer) >= 10 {
        Phase::Terminal
    } else {
        Phase::PostRoll { actor: buyer }
    };
    next
}

#[allow(clippy::too_many_arguments)]
fn v_value_inner<F>(
    context: &GameContext,
    position: &Position,
    depth: u8,
    root_player: PlayerId,
    beam: usize,
    deadline: Option<Instant>,
    stats: &mut WarlordStats,
    outcomes: &mut Vec<WeightedOutcome>,
    leaf: &mut F,
) -> Result<f64, Timeout>
where
    F: FnMut(&GameContext, &Position, PlayerId) -> f64,
{
    stats.nodes += 1;
    if let Some(limit) = deadline {
        if Instant::now() >= limit {
            return Err(Timeout);
        }
    }
    if depth == 0
        || matches!(position.phase, Phase::Terminal)
        || winning_player(position).is_some()
        || position.actor != root_player
    {
        stats.leaf_evals += 1;
        return Ok(leaf(context, position, root_player));
    }

    let mut actions = Vec::with_capacity(64);
    warlord_prune(context, position, &mut actions);
    if actions.is_empty() {
        stats.leaf_evals += 1;
        return Ok(leaf(context, position, root_player));
    }

    if depth == 1 {
        let mut best = f64::NEG_INFINITY;
        for &action in &actions {
            let val = q_value_inner(
                context,
                position,
                action,
                1,
                root_player,
                beam,
                deadline,
                stats,
                outcomes,
                leaf,
            )?;
            if val > best {
                best = val;
            }
        }
        return Ok(best);
    }

    if actions.len() > beam {
        let mut prescored: Vec<(f64, Action)> = Vec::with_capacity(actions.len());
        for &action in &actions {
            let val = q_value_inner(
                context,
                position,
                action,
                1,
                root_player,
                beam,
                deadline,
                stats,
                outcomes,
                leaf,
            )?;
            prescored.push((val, action));
        }
        prescored.sort_by(|a, b| b.0.total_cmp(&a.0));
        actions.clear();
        actions.extend(prescored.into_iter().take(beam).map(|(_, a)| a));
    }

    let mut best = f64::NEG_INFINITY;
    for &action in &actions {
        let val = q_value_inner(
            context,
            position,
            action,
            depth,
            root_player,
            beam,
            deadline,
            stats,
            outcomes,
            leaf,
        )?;
        if val > best {
            best = val;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{initialize_base, NumberPlacement};

    #[test]
    fn warlord_search_completes_depth_2_and_preserves_root() {
        let (context, root) = initialize_base(4, NumberPlacement::OfficialSpiral, 7, 0).unwrap();
        let before = root;
        let result = warlord_search(
            &context,
            &root,
            WarlordConfig {
                budget: Duration::from_secs(2),
                beam: WARLORD_DEFAULT_BEAM,
                max_depth: 2,
            },
        );
        assert!(result.action.is_some());
        assert_eq!(result.stats.completed_depth, 2);
        assert!(result.stats.nodes > 1);
        assert_eq!(root, before);
    }

    #[test]
    fn dev_card_chance_uses_unseen_pool_even_when_card_not_in_bank() {
        let (context, mut pos) =
            initialize_base(2, NumberPlacement::OfficialSpiral, 11, 0).unwrap();
        let p0 = PlayerId::new(0).unwrap();
        let p1 = PlayerId::new(1).unwrap();
        pos.phase = Phase::PostRoll { actor: p0 };
        pos.actor = p0;
        pos.turn_owner = p0;
        // Give p0 resources to buy a dev card
        pos.players[0].hand[Resource::Sheep.index()] = 1;
        pos.players[0].hand[Resource::Wheat.index()] = 1;
        pos.players[0].hand[Resource::Ore.index()] = 1;
        // Put ONLY VictoryPoint in dev_bank, and put 1 Knight in enemy p1's hand.
        // Give p0 9 visible VPs (4 cities + 1 settlement = 9) so drawing VP wins immediately!
        pos.buildings[0] = 1 + catanatron_core::CITY_OFFSET;
        pos.buildings[2] = 1 + catanatron_core::CITY_OFFSET;
        pos.buildings[4] = 1 + catanatron_core::CITY_OFFSET;
        pos.buildings[6] = 1 + catanatron_core::CITY_OFFSET;
        pos.buildings[8] = 1;
        pos.dev_bank = [0, 0, 0, 0, 1]; // only 1 VP in actual bank
        pos.players[1].dev = [1, 0, 0, 0, 0]; // 1 Knight unseen in enemy hand

        let mut stats = WarlordStats::default();
        let mut outcomes = Vec::new();
        let val = q_value(
            &context,
            &pos,
            Action::BuyDevelopmentCard,
            1,
            p0,
            6,
            None,
            &mut stats,
            &mut outcomes,
        )
        .unwrap();
        // Buyer sees 2 unseen cards: 1 VP (win = +1e18) and 1 Knight (non-win ~ 2.7e15).
        // If it had peeked at dev_bank only, val would be 1.0 * 1e18.
        // With unseen expectation, val must be ~0.5 * 1e18 + 0.5 * non_win.
        assert_eq!(stats.chance_children, 2);
        assert!(val > 0.49e18 && val < 0.51e18, "unexpected val={val}");
        let _ = p1;
    }

    #[test]
    fn dice_chance_enumerates_11_sums_not_36_pairs() {
        let (context, mut pos) =
            initialize_base(2, NumberPlacement::OfficialSpiral, 13, 0).unwrap();
        let p0 = PlayerId::new(0).unwrap();
        pos.phase = Phase::PreRoll { actor: p0 };
        pos.actor = p0;
        pos.turn_owner = p0;
        let mut stats = WarlordStats::default();
        let mut outcomes = Vec::new();
        let _ = q_value(
            &context,
            &pos,
            Action::Roll,
            1,
            p0,
            6,
            None,
            &mut stats,
            &mut outcomes,
        )
        .unwrap();
        assert_eq!(stats.chance_children, 11);
    }

    #[test]
    fn robber_prune_keeps_all_opponent_only_tiles() {
        let (context, mut pos) =
            initialize_base(4, NumberPlacement::OfficialSpiral, 17, 0).unwrap();
        let p0 = PlayerId::new(0).unwrap();
        pos.phase = Phase::Robber {
            actor: p0,
            resume_post_roll: true,
        };
        pos.actor = p0;
        pos.turn_owner = p0;
        // Put robber on tile 0.
        pos.robber = 0;
        // Put p0 on a vertex of tile 1; find two other tiles (neither robber tile 0 nor touching p0's node).
        let t1_nodes = land_tile_nodes_on(pos.map, TileId::new(1).unwrap()).unwrap();
        let p0_node = t1_nodes[0];
        pos.buildings[usize::from(p0_node.get())] = 1; // p0
        let disjoint_tiles: Vec<u8> = (1..pos.map.land_tile_count() as u8)
            .filter(|&raw| {
                !land_tile_nodes_on(pos.map, TileId::new(raw).unwrap())
                    .unwrap()
                    .contains(&p0_node)
            })
            .collect();
        let t_p1 = disjoint_tiles[0];
        let t_p2 = *disjoint_tiles.last().unwrap();
        let p1_node = land_tile_nodes_on(pos.map, TileId::new(t_p1).unwrap()).unwrap()[0];
        pos.buildings[usize::from(p1_node.get())] = 2; // p1
        let p2_node = land_tile_nodes_on(pos.map, TileId::new(t_p2).unwrap())
            .unwrap()
            .into_iter()
            .find(|&n| n != p1_node)
            .unwrap();
        pos.buildings[usize::from(p2_node.get())] = 3; // p2

        let mut pruned = Vec::new();
        warlord_prune(&context, &pos, &mut pruned);
        assert!(!pruned.is_empty());
        // None of the kept moves may target any tile touching p0_node (including tile 1).
        for action in &pruned {
            let Action::MoveRobber { tile, .. } = action else {
                panic!("expected MoveRobber");
            };
            assert!(
                !land_tile_nodes_on(pos.map, *tile)
                    .unwrap()
                    .contains(&p0_node),
                "tile {} touches p0",
                tile.get()
            );
        }
        // Both t_p1 (p1) and t_p2 (p2) must be kept.
        assert!(pruned
            .iter()
            .any(|a| matches!(a, Action::MoveRobber { tile, .. } if tile.get() == t_p1)));
        assert!(pruned
            .iter()
            .any(|a| matches!(a, Action::MoveRobber { tile, .. } if tile.get() == t_p2)));
    }

    #[test]
    fn warlord_search_with_leaf_matches_warlord_search_at_fixed_depth() {
        let (context, root) = initialize_base(4, NumberPlacement::OfficialSpiral, 7, 0).unwrap();
        let baseline = warlord_search(
            &context,
            &root,
            WarlordConfig {
                budget: Duration::from_secs(10),
                beam: WARLORD_DEFAULT_BEAM,
                max_depth: 2,
            },
        );
        let mut leaf = |ctx: &GameContext, pos: &Position, p: PlayerId| warlord_value(ctx, pos, p);
        let custom = warlord_search_with_leaf(
            &context,
            &root,
            WarlordConfig {
                budget: Duration::ZERO,
                beam: WARLORD_DEFAULT_BEAM,
                max_depth: 2,
            },
            false,
            &mut leaf,
        );
        assert_eq!(custom.action, baseline.action);
        assert_eq!(custom.value, baseline.value);
        assert_eq!(custom.stats.completed_depth, 2);
        assert_eq!(custom.stats.nodes, baseline.stats.nodes);
        assert_eq!(custom.stats.leaf_evals, baseline.stats.leaf_evals);
    }
}
