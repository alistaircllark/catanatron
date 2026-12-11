//! State feature extraction for Sage and the v1 Warlord baseline.
//!
//! - `V1_FEATURE_NAMES` (46 features) mirrors `FEATURE_NAMES` in
//!   `catanatron/catanatron/players/warlord_features.py`.
//! - `WARLORD_TERM_FEATURE_NAMES` (21 features) exposes every term from
//!   `catanatron_search::warlord_value_terms`, unweighted, plus a terminal indicator.
//! - `SAGE_FEATURE_NAMES` (67 features) is their fixed concatenation (`V1` ++ `WARLORD_TERM`).

use std::fs;
use std::path::Path;

use catanatron_core::{
    actual_victory_points, building_belongs_to, building_owner, building_production,
    edge_endpoints_on, land_tile_nodes_on, EdgeId, GameContext, PlayerId, Position, Resource,
    TileId, BASE_NODE_COUNT, CITY_OFFSET, MAX_PLAYERS,
};
use catanatron_search::{visible_victory_points, winning_player};
use serde::Serialize;

pub const FEATURES_VERSION: &str = "sage-features-v1";
pub const V1_FEATURE_COUNT: usize = 46;
pub const WARLORD_TERM_COUNT: usize = 21;
pub const SAGE_FEATURE_COUNT: usize = V1_FEATURE_COUNT + WARLORD_TERM_COUNT;

/// Exact mirror of `FEATURE_NAMES` in `catanatron/catanatron/players/warlord_features.py`.
pub const V1_FEATURE_NAMES: [&str; V1_FEATURE_COUNT] = [
    "my_vp",
    "my_public_vp",
    "my_prod_WOOD",
    "my_prod_BRICK",
    "my_prod_SHEEP",
    "my_prod_WHEAT",
    "my_prod_ORE",
    "my_prod",
    "my_variety",
    "my_settlements",
    "my_cities",
    "my_roads",
    "my_road_len",
    "my_has_road",
    "my_has_army",
    "my_knights",
    "my_devs",
    "my_hand_WOOD",
    "my_hand_BRICK",
    "my_hand_SHEEP",
    "my_hand_WHEAT",
    "my_hand_ORE",
    "my_hand",
    "my_over7",
    "my_buildable",
    "my_reach0",
    "my_reach1",
    "my_port_any",
    "my_port_matched_prod",
    "city_progress",
    "settle_progress",
    "my_settlements_left",
    "my_cities_left",
    "turn",
    "enemy_max_vp",
    "enemy_mean_vp",
    "vp_lead",
    "enemy_leader_prod",
    "enemy_mean_prod",
    "enemy_max_devs",
    "enemy_max_knights",
    "enemy_max_road_len",
    "enemy_mean_hand",
    "num_players",
    "my_turn",
    "robber_on_me",
];

/// Every term from `catanatron_search::warlord_value_terms`, unweighted, plus `wt_terminal`.
///
/// For any non-terminal position (`wt_terminal == 0.0`), `warlord_value` is an exact linear
/// combination of `wt_vps..=wt_army_size` using `WARLORD_WEIGHTS`.
pub const WARLORD_TERM_FEATURE_NAMES: [&str; WARLORD_TERM_COUNT] = [
    "wt_terminal",
    "wt_vps",
    "wt_enemy_max_vps",
    "wt_production",
    "wt_variety",
    "wt_enemy_production",
    "wt_reachable_production_0",
    "wt_reachable_production_1",
    "wt_buildable_nodes",
    "wt_num_tiles",
    "wt_hand_synergy",
    "wt_city_progress",
    "wt_settlement_progress",
    "wt_road_progress",
    "wt_dev_progress",
    "wt_hand_resources",
    "wt_discard_penalty",
    "wt_longest_road_blocked",
    "wt_longest_road_open",
    "wt_hand_devs",
    "wt_army_size",
];

pub const SAGE_FEATURE_NAMES: [&str; SAGE_FEATURE_COUNT] = [
    // v1 features (0..46)
    "my_vp",
    "my_public_vp",
    "my_prod_WOOD",
    "my_prod_BRICK",
    "my_prod_SHEEP",
    "my_prod_WHEAT",
    "my_prod_ORE",
    "my_prod",
    "my_variety",
    "my_settlements",
    "my_cities",
    "my_roads",
    "my_road_len",
    "my_has_road",
    "my_has_army",
    "my_knights",
    "my_devs",
    "my_hand_WOOD",
    "my_hand_BRICK",
    "my_hand_SHEEP",
    "my_hand_WHEAT",
    "my_hand_ORE",
    "my_hand",
    "my_over7",
    "my_buildable",
    "my_reach0",
    "my_reach1",
    "my_port_any",
    "my_port_matched_prod",
    "city_progress",
    "settle_progress",
    "my_settlements_left",
    "my_cities_left",
    "turn",
    "enemy_max_vp",
    "enemy_mean_vp",
    "vp_lead",
    "enemy_leader_prod",
    "enemy_mean_prod",
    "enemy_max_devs",
    "enemy_max_knights",
    "enemy_max_road_len",
    "enemy_mean_hand",
    "num_players",
    "my_turn",
    "robber_on_me",
    // unweighted warlord_value_terms (46..67)
    "wt_terminal",
    "wt_vps",
    "wt_enemy_max_vps",
    "wt_production",
    "wt_variety",
    "wt_enemy_production",
    "wt_reachable_production_0",
    "wt_reachable_production_1",
    "wt_buildable_nodes",
    "wt_num_tiles",
    "wt_hand_synergy",
    "wt_city_progress",
    "wt_settlement_progress",
    "wt_road_progress",
    "wt_dev_progress",
    "wt_hand_resources",
    "wt_discard_penalty",
    "wt_longest_road_blocked",
    "wt_longest_road_open",
    "wt_hand_devs",
    "wt_army_size",
];

#[derive(Serialize)]
pub struct FeatureNamesManifest {
    pub version: &'static str,
    pub v1_feature_count: usize,
    pub warlord_term_count: usize,
    pub total_feature_count: usize,
    pub v1_feature_names: Vec<&'static str>,
    pub warlord_term_feature_names: Vec<&'static str>,
    pub feature_names: Vec<&'static str>,
}

pub fn feature_names_manifest() -> FeatureNamesManifest {
    FeatureNamesManifest {
        version: FEATURES_VERSION,
        v1_feature_count: V1_FEATURE_COUNT,
        warlord_term_count: WARLORD_TERM_COUNT,
        total_feature_count: SAGE_FEATURE_COUNT,
        v1_feature_names: V1_FEATURE_NAMES.to_vec(),
        warlord_term_feature_names: WARLORD_TERM_FEATURE_NAMES.to_vec(),
        feature_names: SAGE_FEATURE_NAMES.to_vec(),
    }
}

pub fn write_feature_names_json(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
    }
    let body = serde_json::to_string_pretty(&feature_names_manifest())
        .map_err(|e| format!("failed to serialize feature names: {e}"))?;
    fs::write(path, body)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

#[inline]
fn number_probability(number: u8) -> f64 {
    f64::from(6_i16 - (7_i16 - i16::from(number)).abs()) / 36.0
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

/// Extracts all 67 Sage features (`V1` ++ unweighted `warlord_value_terms`) into `out`
/// with zero heap allocations.
pub fn extract_sage_features(
    context: &GameContext,
    position: &Position,
    player: PlayerId,
    out: &mut [f64; SAGE_FEATURE_COUNT],
) {
    let me = usize::from(player.get());
    let map = position.map;
    let tile_count = map.land_tile_count();
    let node_count = map.node_count();
    let edge_count = map.edge_count();

    let mut prod = [[0.0_f64; 5]; MAX_PLAYERS];
    let mut node_total_prob = [0.0_f64; BASE_NODE_COUNT];
    let mut owned_tiles_mask = 0_u32;
    let mut robber_on_me = false;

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
                    if is_robbed {
                        robber_on_me = true;
                    }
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

    let my_prod: f64 = prod[me].iter().sum();
    let variety = prod[me].iter().filter(|&&v| v > 0.0).count() as f64;

    // Buildings & reachability
    let my_road_code = player.get() + 1;
    let my_settlement_code = player.get() + 1;
    let my_city_code = player.get() + 1 + CITY_OFFSET;
    let mut occupied_mask = 0_u64;
    let mut my_buildings_mask = 0_u64;
    let mut enemy_buildings_mask = 0_u64;
    let mut my_settlements = 0_u32;
    let mut my_cities = 0_u32;

    for (n, &b) in position.buildings.iter().enumerate().take(node_count) {
        if b != 0 {
            let bit = 1_u64 << n;
            occupied_mask |= bit;
            if building_belongs_to(b, player) {
                my_buildings_mask |= bit;
                if b == my_settlement_code {
                    my_settlements += 1;
                } else if b == my_city_code {
                    my_cities += 1;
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

    // Ports
    let mut has_port_any = false;
    let mut port_res_mask = 0_u8;
    for port in context.ports.iter().flatten() {
        let owned = port
            .nodes
            .iter()
            .any(|node| building_belongs_to(position.buildings[usize::from(node.get())], player));
        if owned {
            match port.resource {
                None => has_port_any = true,
                Some(res) => port_res_mask |= 1_u8 << res.index(),
            }
        }
    }
    let mut port_matched_prod = 0.0_f64;
    for res in Resource::ALL {
        if port_res_mask & (1_u8 << res.index()) != 0 {
            port_matched_prod += prod[me][res.index()];
        }
    }

    // Our hand & plan progress
    let ps = &position.players[me];
    let wood = ps.hand[Resource::Wood.index()];
    let brick = ps.hand[Resource::Brick.index()];
    let sheep = ps.hand[Resource::Sheep.index()];
    let wheat = ps.hand[Resource::Wheat.index()];
    let ore = ps.hand[Resource::Ore.index()];
    let num_hand: u16 = ps.hand.iter().map(|&c| u16::from(c)).sum();
    let num_devs: u16 = ps.dev.iter().map(|&c| u16::from(c)).sum();

    let city_progress_ungated = f64::from(wheat.min(2) + ore.min(3)) / 5.0;
    let settle_progress_ungated =
        f64::from(wheat.min(1) + sheep.min(1) + brick.min(1) + wood.min(1)) / 4.0;

    let distance_to_city = f64::from(2_u8.saturating_sub(wheat) + 3_u8.saturating_sub(ore)) / 5.0;
    let distance_to_settlement = f64::from(
        1_u8.saturating_sub(wheat)
            + 1_u8.saturating_sub(sheep)
            + 1_u8.saturating_sub(brick)
            + 1_u8.saturating_sub(wood),
    ) / 4.0;
    let hand_synergy = (2.0 - distance_to_city - distance_to_settlement) / 2.0;

    let can_city = my_settlements > 0 && ps.pieces[2] > 0;
    let can_settle = num_buildable > 0 && ps.pieces[1] > 0;
    let wt_city_progress = if can_city { city_progress_ungated } else { 0.0 };
    let wt_settlement_progress = if can_settle {
        settle_progress_ungated
    } else {
        0.0
    };
    let wt_road_progress = if !can_settle && ps.pieces[0] > 0 {
        f64::from(wood.min(1) + brick.min(1)) / 2.0
    } else {
        0.0
    };
    let wt_dev_progress = f64::from(ore.min(1) + wheat.min(1) + sheep.min(1)) / 3.0;

    let my_vp = actual_victory_points(position, player);
    let my_public_vp = visible_victory_points(position, player);

    // Opponents
    let mut enemy_max_vp = 0_u8;
    let mut enemy_sum_vp = 0_u16;
    let mut enemy_sum_prod = 0.0_f64;
    let mut enemy_threat_prod_sum = 0.0_f64;
    let mut enemy_leader_vp = 0_u8;
    let mut enemy_leader_prod = -1.0_f64;
    let mut enemy_max_devs = 0_u16;
    let mut enemy_max_knights = 0_u8;
    let mut enemy_max_road_len = 0_u8;
    let mut enemy_sum_hand = 0_u16;
    let mut enemy_count = 0_u8;

    for raw in 0..position.player_count {
        if raw == player.get() {
            continue;
        }
        enemy_count += 1;
        let idx = usize::from(raw);
        let enemy = PlayerId::new(raw).expect("active player");
        let evp = visible_victory_points(position, enemy);
        let eprod: f64 = prod[idx].iter().sum();
        let eps = &position.players[idx];
        let edevs: u16 = eps.dev.iter().map(|&c| u16::from(c)).sum();
        let ehand: u16 = eps.hand.iter().map(|&c| u16::from(c)).sum();

        enemy_max_vp = enemy_max_vp.max(evp);
        enemy_sum_vp += u16::from(evp);
        enemy_sum_prod += eprod;
        enemy_threat_prod_sum +=
            eprod * (1.0 + catanatron_search::WARLORD_WEIGHTS.enemy_threat_slope * f64::from(evp));

        if enemy_leader_prod < 0.0
            || evp > enemy_leader_vp
            || (evp == enemy_leader_vp && eprod > enemy_leader_prod)
        {
            enemy_leader_vp = evp;
            enemy_leader_prod = eprod;
        }

        enemy_max_devs = enemy_max_devs.max(edevs);
        enemy_max_knights = enemy_max_knights.max(eps.played_knights);
        enemy_max_road_len = enemy_max_road_len.max(position.longest_road_lengths[idx]);
        enemy_sum_hand += ehand;
    }
    let denom_enemies = f64::from(enemy_count.max(1));
    let enemy_mean_vp = f64::from(enemy_sum_vp) / denom_enemies;
    let enemy_mean_prod = enemy_sum_prod / denom_enemies;
    let enemy_mean_hand = f64::from(enemy_sum_hand) / denom_enemies;
    let wt_enemy_production = enemy_threat_prod_sum / denom_enemies;
    if enemy_leader_prod < 0.0 {
        enemy_leader_prod = 0.0;
    }

    let wt_terminal = match winning_player(position) {
        Some(winner) if winner == player => 1.0,
        Some(_) => -1.0,
        None => 0.0,
    };

    let my_road_len = f64::from(position.longest_road_lengths[me]);
    let over7 = if num_hand > 7 { 1.0 } else { 0.0 };

    // Populate v1 features (0..46)
    out[0] = f64::from(my_vp);
    out[1] = f64::from(my_public_vp);
    out[2] = prod[me][Resource::Wood.index()];
    out[3] = prod[me][Resource::Brick.index()];
    out[4] = prod[me][Resource::Sheep.index()];
    out[5] = prod[me][Resource::Wheat.index()];
    out[6] = prod[me][Resource::Ore.index()];
    out[7] = my_prod;
    out[8] = variety;
    out[9] = f64::from(my_settlements);
    out[10] = f64::from(my_cities);
    out[11] = f64::from(15_u8.saturating_sub(ps.pieces[0]));
    out[12] = my_road_len;
    out[13] = if position.longest_road_holder == Some(player) {
        1.0
    } else {
        0.0
    };
    out[14] = if position.largest_army_holder == Some(player) {
        1.0
    } else {
        0.0
    };
    out[15] = f64::from(ps.played_knights);
    out[16] = f64::from(num_devs);
    out[17] = f64::from(wood);
    out[18] = f64::from(brick);
    out[19] = f64::from(sheep);
    out[20] = f64::from(wheat);
    out[21] = f64::from(ore);
    out[22] = f64::from(num_hand);
    out[23] = over7;
    out[24] = f64::from(num_buildable);
    out[25] = reach0;
    out[26] = reach1;
    out[27] = if has_port_any { 1.0 } else { 0.0 };
    out[28] = port_matched_prod;
    out[29] = city_progress_ungated;
    out[30] = settle_progress_ungated;
    out[31] = f64::from(ps.pieces[1]);
    out[32] = f64::from(ps.pieces[2]);
    out[33] = f64::from(position.turns) / 100.0;
    out[34] = f64::from(enemy_max_vp);
    out[35] = enemy_mean_vp;
    out[36] = f64::from(my_vp) - f64::from(enemy_max_vp);
    out[37] = enemy_leader_prod;
    out[38] = enemy_mean_prod;
    out[39] = f64::from(enemy_max_devs);
    out[40] = f64::from(enemy_max_knights);
    out[41] = f64::from(enemy_max_road_len);
    out[42] = enemy_mean_hand;
    out[43] = f64::from(position.player_count);
    out[44] = if position.actor == player { 1.0 } else { 0.0 };
    out[45] = if robber_on_me { 1.0 } else { 0.0 };

    // Populate unweighted warlord_value_terms (46..67)
    out[46] = wt_terminal;
    out[47] = f64::from(my_public_vp);
    out[48] = f64::from(enemy_max_vp);
    out[49] = my_prod;
    out[50] = variety;
    out[51] = wt_enemy_production;
    out[52] = reach0;
    out[53] = reach1;
    out[54] = f64::from(num_buildable);
    out[55] = f64::from(owned_tiles_mask.count_ones());
    out[56] = hand_synergy;
    out[57] = wt_city_progress;
    out[58] = wt_settlement_progress;
    out[59] = wt_road_progress;
    out[60] = wt_dev_progress;
    out[61] = f64::from(num_hand);
    out[62] = over7;
    out[63] = if num_buildable == 0 { my_road_len } else { 0.0 };
    out[64] = if num_buildable > 0 { my_road_len } else { 0.0 };
    out[65] = f64::from(num_devs);
    out[66] = f64::from(ps.played_knights);
}

/// Extracts only the 46 v1 features into `out` with zero heap allocations.
pub fn extract_v1_features(
    context: &GameContext,
    position: &Position,
    player: PlayerId,
    out: &mut [f64; V1_FEATURE_COUNT],
) {
    let mut full = [0.0_f64; SAGE_FEATURE_COUNT];
    extract_sage_features(context, position, player, &mut full);
    out.copy_from_slice(&full[..V1_FEATURE_COUNT]);
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use catanatron_core::{
        apply_checked_with_context, apply_outcome_checked_with_context, Phase, Status,
    };
    use catanatron_search::{
        choose_action, derive_seed, initialize_base, sample_outcome, warlord_value,
        NumberPlacement, Policy, SearchRng, StreamKind, WARLORD_WEIGHTS,
    };

    use super::*;

    #[test]
    fn feature_names_are_consistent_and_unique() {
        assert_eq!(&SAGE_FEATURE_NAMES[..V1_FEATURE_COUNT], &V1_FEATURE_NAMES);
        assert_eq!(
            &SAGE_FEATURE_NAMES[V1_FEATURE_COUNT..],
            &WARLORD_TERM_FEATURE_NAMES
        );
        let uniq: HashSet<&str> = SAGE_FEATURE_NAMES.iter().copied().collect();
        assert_eq!(uniq.len(), SAGE_FEATURE_COUNT);
    }

    #[test]
    fn unweighted_warlord_terms_reconstruct_warlord_value_exactly() {
        let (context, mut pos) =
            initialize_base(4, NumberPlacement::OfficialSpiral, 42, 0).unwrap();
        let mut chance = SearchRng::from_seed(derive_seed(42, 0, 1, StreamKind::Chance));
        let mut policy = SearchRng::from_seed(derive_seed(42, 0, 1, StreamKind::Policy));
        let mut actions = Vec::new();
        let mut outcomes = Vec::new();
        let mut checked = 0_usize;

        for _ in 0..400 {
            if matches!(pos.phase, Phase::Terminal) || winning_player(&pos).is_some() {
                break;
            }
            if matches!(pos.phase, Phase::Chance { .. }) {
                let outcome = sample_outcome(&pos, &mut chance, &mut outcomes).unwrap();
                apply_outcome_checked_with_context(&mut pos, &context, outcome).unwrap();
                continue;
            }
            for raw in 0..pos.player_count {
                let p = PlayerId::new(raw).unwrap();
                let mut f = [0.0_f64; SAGE_FEATURE_COUNT];
                extract_sage_features(&context, &pos, p, &mut f);
                let mut v1 = [0.0_f64; V1_FEATURE_COUNT];
                extract_v1_features(&context, &pos, p, &mut v1);
                assert_eq!(&f[..V1_FEATURE_COUNT], &v1);

                assert_eq!(f[46], 0.0); // non-terminal
                let w = &WARLORD_WEIGHTS;
                let recon = f[47] * w.vps
                    + f[48] * w.enemy_max_vps
                    + f[49] * w.production
                    + f[50] * w.variety
                    + f[51] * w.enemy_production
                    + f[52] * w.reachable_production_0
                    + f[53] * w.reachable_production_1
                    + f[54] * w.buildable_nodes
                    + f[55] * w.num_tiles
                    + f[56] * w.hand_synergy
                    + f[57] * w.city_progress
                    + f[58] * w.settlement_progress
                    + f[59] * w.road_progress
                    + f[60] * w.dev_progress
                    + f[61] * w.hand_resources
                    + f[62] * w.discard_penalty
                    + f[63] * w.longest_road
                    + f[64] * 0.1
                    + f[65] * w.hand_devs
                    + f[66] * w.army_size;
                let expected = warlord_value(&context, &pos, p);
                let denom = expected.abs().max(1.0);
                assert!(
                    (recon - expected).abs() / denom < 1e-12,
                    "mismatch recon={recon} expected={expected}"
                );
                checked += 1;
            }
            catanatron_core::generate_actions_with_context(&pos, &context, &mut actions);
            let action = choose_action(&actions, Policy::Weighted, &mut policy).unwrap();
            let actor = pos.actor;
            let tr = apply_checked_with_context(&mut pos, &context, actor, action).unwrap();
            if matches!(tr.status, Status::Won(_) | Status::Truncated(_)) {
                break;
            }
        }
        assert!(checked >= 200);
    }
}
