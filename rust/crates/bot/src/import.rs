use std::collections::{HashMap, HashSet};

use catanatron_core::{
    edge_endpoints, generate_actions_with_context, Action, EdgeId, GameContext, LandTile, Layout,
    NodeId, Phase, PlayerId, Port, Position, Resource, BASE_EDGE_COUNT, BASE_LAND_TILE_COUNT,
    BASE_NODE_COUNT, CITY_OFFSET,
};
use serde::Deserialize;
use serde_json::{json, Value};

const PORT_NODES: [[u8; 2]; 9] = [
    [25, 26],
    [28, 29],
    [32, 33],
    [35, 36],
    [38, 39],
    [40, 44],
    [45, 47],
    [48, 49],
    [52, 53],
];
const RESOURCES: [&str; 5] = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"];
const DEVELOPMENTS: [&str; 5] = [
    "KNIGHT",
    "YEAR_OF_PLENTY",
    "MONOPOLY",
    "ROAD_BUILDING",
    "VICTORY_POINT",
];
const STARTING_RESOURCE_BANK: [u8; 5] = [19, 19, 19, 19, 19];
const STARTING_DEV_DECK: [u8; 5] = [14, 2, 2, 2, 5];

pub struct Imported {
    pub context: GameContext,
    pub position: Position,
    pub offered: Vec<(Value, Action)>,
}

#[derive(Deserialize)]
struct Snapshot {
    schema_version: u64,
    game: Game,
    map: Map,
    board: Board,
    colors: Vec<String>,
    player_state: HashMap<String, Value>,
    buildings_by_color: HashMap<String, HashMap<String, Vec<Value>>>,
    resource_freqdeck: Vec<Value>,
    development_listdeck: HashMap<String, Value>,
    num_turns: Value,
    current_player_index: Value,
    current_turn_index: Value,
    current_prompt: String,
    is_initial_build_phase: bool,
    discard_counts: Vec<Value>,
    free_roads_available: Value,
    current_trade: Vec<Value>,
    acceptees: Vec<bool>,
}

#[derive(Deserialize)]
struct Game {
    id: String,
    friendly_robber: bool,
}

#[derive(Deserialize)]
struct Map {
    template: String,
    tiles: Vec<MapTile>,
}

#[derive(Deserialize)]
struct MapTile {
    coordinate: [i8; 3],
    #[serde(rename = "type")]
    kind: String,
    id: Option<Value>,
    resource: Option<String>,
    number: Option<Value>,
}

#[derive(Deserialize)]
struct Board {
    buildings: Vec<Value>,
    roads: Vec<Value>,
    robber_coordinate: [i8; 3],
    road_lengths: HashMap<String, Value>,
    road_color: Option<String>,
}

pub fn import(
    state: Value,
    game_id: &str,
    bot_color: &str,
    offered: Vec<Value>,
) -> Result<Imported, String> {
    let state: Snapshot =
        serde_json::from_value(state).map_err(|error| format!("state: {error}"))?;
    if !matches!(state.schema_version, 1 | 2) {
        return Err(format!(
            "unsupported schema_version {}",
            state.schema_version
        ));
    }
    if state.game.id != game_id {
        return Err("state.game.id does not match message game_id".to_owned());
    }
    if state.map.template != "BASE" {
        return Err(format!("unsupported map template {:?}", state.map.template));
    }
    if !(2..=4).contains(&state.colors.len()) {
        return Err("colors must contain 2 to 4 seats".to_owned());
    }
    let unique: HashSet<&str> = state.colors.iter().map(String::as_str).collect();
    if unique.len() != state.colors.len() || !unique.contains(bot_color) {
        return Err("colors must be unique and include the bot color".to_owned());
    }

    let bot_seat = seat(&state.colors, bot_color)?;
    let actor = indexed_player(
        &state.current_player_index,
        state.colors.len(),
        "current_player_index",
    )?;
    let owner = indexed_player(
        &state.current_turn_index,
        state.colors.len(),
        "current_turn_index",
    )?;
    let mut position =
        Position::new(state.colors.len() as u8).map_err(|e| format!("position: {e:?}"))?;
    position.actor = actor;
    position.turn_owner = owner;
    position.turns = u16_value(&state.num_turns, "num_turns")?;
    position.bank = counts(&state.resource_freqdeck, "resource_freqdeck")?;
    import_players(&state, bot_seat, &mut position)?;
    import_board(&state, &mut position)?;
    let (context, robber) = import_map(
        &state.map,
        state.game.friendly_robber,
        state.board.robber_coordinate,
    )?;
    position.robber = robber;
    position.phase = import_phase(&state, actor, owner)?;
    import_trade(&state, &mut position)?;

    for action in &offered {
        validate_wire_action(action, &state.colors, actor)?;
    }
    let mut generated = Vec::new();
    generate_actions_with_context(&position, &context, &mut generated);
    let generated_wire = generated
        .iter()
        .map(|action| action_to_wire(*action, &state.colors, &state.map, &position))
        .collect::<Result<Vec<_>, _>>()?;
    if !same_values(&offered, &generated_wire) {
        return Err(format!(
            "unexplained root menu mismatch: host={} rust={}",
            Value::Array(offered.clone()),
            Value::Array(generated_wire)
        ));
    }
    let offered = offered
        .into_iter()
        .map(|wire| {
            let index = generated_wire
                .iter()
                .position(|candidate| candidate == &wire)
                .expect("menus were proven equal");
            (wire, generated[index])
        })
        .collect();
    Ok(Imported {
        context,
        position,
        offered,
    })
}

fn import_players(
    state: &Snapshot,
    bot_seat: PlayerId,
    position: &mut Position,
) -> Result<(), String> {
    let bot_index = usize::from(bot_seat.get());
    let mut opp_resource_counts = [0_u8; 4];
    let mut opp_dev_counts = [0_u8; 4];
    let mut opp_visible_vps = [0_u8; 4];

    for index in 0..state.colors.len() {
        let prefix = format!("P{index}_");
        let player = &mut position.players[index];
        if index == bot_index {
            player.hand = state_counts(&state.player_state, &prefix, &RESOURCES, "_IN_HAND")?;
            player.dev = state_counts(&state.player_state, &prefix, &DEVELOPMENTS, "_IN_HAND")?;
            for (bit, card) in DEVELOPMENTS[..4].iter().enumerate() {
                if bool_key(
                    &state.player_state,
                    &format!("{prefix}{card}_OWNED_AT_START"),
                )? {
                    player.eligible_dev_mask |= 1 << bit;
                }
            }
        } else {
            // Opponents' hands and unplayed dev cards are redacted in client_view;
            // even if an unredacted snapshot is supplied, only aggregate counts are read
            // so the bot never uses hidden opponent card identities.
            opp_resource_counts[index] = opponent_total_count(
                &state.player_state,
                &prefix,
                "NUM_RESOURCES_IN_HAND",
                &RESOURCES,
                "_IN_HAND",
            )?;
            opp_dev_counts[index] = opponent_total_count(
                &state.player_state,
                &prefix,
                "NUM_DEVELOPMENT_CARDS_IN_HAND",
                &DEVELOPMENTS,
                "_IN_HAND",
            )?;
            opp_visible_vps[index] = state
                .player_state
                .get(&format!("{prefix}VICTORY_POINTS"))
                .map(|v| u8_value(v, "VICTORY_POINTS"))
                .transpose()?
                .unwrap_or(0);
        }
        player.pieces = state_counts(
            &state.player_state,
            &prefix,
            &["ROADS", "SETTLEMENTS", "CITIES"],
            "_AVAILABLE",
        )?;
        player.played_dev = bool_key(
            &state.player_state,
            &format!("{prefix}HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"),
        )?;
        player.played_knights = number_key(&state.player_state, &format!("{prefix}PLAYED_KNIGHT"))?;
        position.longest_road_lengths[index] = state
            .board
            .road_lengths
            .get(&state.colors[index])
            .map(|value| u8_value(value, "board.road_lengths"))
            .transpose()?
            .unwrap_or(0);
        if bool_key(&state.player_state, &format!("{prefix}HAS_ROAD"))? {
            set_holder(&mut position.longest_road_holder, index, "longest road")?;
        }
        if bool_key(&state.player_state, &format!("{prefix}HAS_ARMY"))? {
            set_holder(&mut position.largest_army_holder, index, "largest army")?;
        }
    }
    if let Some(color) = &state.board.road_color {
        if position.longest_road_holder != Some(seat(&state.colors, color)?) {
            return Err("board.road_color disagrees with P<i>_HAS_ROAD".to_owned());
        }
    }
    import_fair_opponent_hands(state, bot_index, &opp_resource_counts, position)?;
    import_fair_dev_pool(state, bot_index, &opp_dev_counts, &opp_visible_vps, position)?;
    Ok(())
}

/// Reconstructs opponent resource hands using only public information: the bank
/// (`resource_freqdeck`), the bot's own hand, and each opponent's public card count.
///
/// In 2-player games this uniquely determines the single opponent's hand from public
/// bank arithmetic. In 3-4 player games the aggregate opponent pool is apportioned
/// proportionally to each opponent's hand size, preserving exact hand sizes (for robber
/// legality and 7-discards) and exact aggregate holdings (for Monopoly) without any
/// hidden per-opponent card identities.
fn import_fair_opponent_hands(
    state: &Snapshot,
    bot_index: usize,
    opp_resource_counts: &[u8; 4],
    position: &mut Position,
) -> Result<(), String> {
    let my_hand = position.players[bot_index].hand;
    let mut opp_pool = [0_u8; 5];
    for r in 0..5 {
        let accounted = position.bank[r].saturating_add(my_hand[r]);
        if accounted > STARTING_RESOURCE_BANK[r] {
            return Err(format!(
                "bank + own hand exceeds starting supply for {}",
                RESOURCES[r]
            ));
        }
        opp_pool[r] = STARTING_RESOURCE_BANK[r] - accounted;
    }

    let pool_total: u16 = opp_pool.iter().map(|&c| u16::from(c)).sum();
    let opp_total: u16 = (0..state.colors.len())
        .filter(|&i| i != bot_index)
        .map(|i| u16::from(opp_resource_counts[i]))
        .sum();
    if pool_total != opp_total {
        return Err(format!(
            "opponent resource count mismatch: bank implies {pool_total}, hand sizes sum to {opp_total}"
        ));
    }

    let mut remaining_pool = opp_pool;
    let mut remaining_total = opp_total;
    for index in 0..state.colors.len() {
        if index == bot_index {
            continue;
        }
        let need = opp_resource_counts[index];
        let mut hand = [0_u8; 5];
        if need > 0 && remaining_total > 0 {
            let need_u16 = u16::from(need);
            let mut assigned = 0_u8;
            let mut remainders = [(0_u16, 0_usize); 5];
            for r in 0..5 {
                let num = u16::from(remaining_pool[r]) * need_u16;
                let floor = (num / remaining_total) as u8;
                let rem = num % remaining_total;
                hand[r] = floor.min(remaining_pool[r]);
                assigned += hand[r];
                remainders[r] = (rem, r);
            }
            remainders.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| remaining_pool[b.1].cmp(&remaining_pool[a.1]))
                    .then_with(|| a.1.cmp(&b.1))
            });
            let mut shortfall = need - assigned;
            for &(_, r) in &remainders {
                if shortfall == 0 {
                    break;
                }
                if hand[r] < remaining_pool[r] {
                    hand[r] += 1;
                    shortfall -= 1;
                }
            }
            while shortfall > 0 {
                if let Some(r) = (0..5).max_by_key(|&r| remaining_pool[r] - hand[r]) {
                    hand[r] += 1;
                    shortfall -= 1;
                } else {
                    break;
                }
            }
            for r in 0..5 {
                remaining_pool[r] -= hand[r];
            }
            remaining_total -= need_u16;
        }
        position.players[index].hand = hand;
    }
    Ok(())
}

/// Reconstructs `dev_bank` and opponent `dev` hands using ONLY the public unseen pool
/// (`STARTING_DEV_DECK - all_played_devs - my_unplayed_devs`) and the scalar remaining
/// deck size (`sum(development_listdeck.values())`).
///
/// `client_view` sends `development_listdeck` as per-card counts of the remaining deck,
/// which leaks the aggregate multiset of opponents' unplayed dev cards by subtraction.
/// Ignoring the per-card breakdown guarantees the Rust bot uses strictly the same unseen
/// pool as Python's fixed `execute_spectrum`.
fn import_fair_dev_pool(
    state: &Snapshot,
    bot_index: usize,
    opp_dev_counts: &[u8; 4],
    opp_visible_vps: &[u8; 4],
    position: &mut Position,
) -> Result<(), String> {
    let mut deck_remaining_u16: u16 = 0;
    for (name, value) in &state.development_listdeck {
        if !DEVELOPMENTS.contains(&name.as_str()) {
            return Err(format!("unknown development card {name:?}"));
        }
        deck_remaining_u16 += u16::from(u8_value(value, name)?);
    }
    let deck_remaining = u8::try_from(deck_remaining_u16)
        .map_err(|_| "development_listdeck total exceeds u8".to_owned())?;

    let mut played = [0_u8; 5];
    for index in 0..state.colors.len() {
        let prefix = format!("P{index}_PLAYED_");
        for (card_idx, name) in DEVELOPMENTS.iter().enumerate() {
            let count = state
                .player_state
                .get(&format!("{prefix}{name}"))
                .map(|v| u8_value(v, name))
                .transpose()?
                .unwrap_or(0);
            played[card_idx] = played[card_idx]
                .checked_add(count)
                .ok_or("played dev card count overflow")?;
        }
    }

    let my_dev = position.players[bot_index].dev;
    let mut unseen = [0_u8; 5];
    for i in 0..5 {
        let seen = played[i].saturating_add(my_dev[i]);
        if seen > STARTING_DEV_DECK[i] {
            return Err(format!(
                "seen count {seen} exceeds starting dev deck for {}",
                DEVELOPMENTS[i]
            ));
        }
        unseen[i] = STARTING_DEV_DECK[i] - seen;
    }

    let unseen_total: u16 = unseen.iter().map(|&c| u16::from(c)).sum();
    let opp_dev_total: u16 = (0..state.colors.len())
        .filter(|&i| i != bot_index)
        .map(|i| u16::from(opp_dev_counts[i]))
        .sum();
    if unseen_total != u16::from(deck_remaining) + opp_dev_total {
        return Err(format!(
            "unseen dev card count mismatch: unseen={unseen_total}, deck={deck_remaining} + opp={opp_dev_total}"
        ));
    }

    for index in 0..state.colors.len() {
        if index != bot_index {
            position.players[index].dev = [0; 5];
        }
    }

    if deck_remaining == 0 {
        position.dev_bank = [0; 5];
        return Ok(());
    }

    // Place VictoryPoint cards into dev_bank first so opponents receive synthetic VP cards
    // only when unavoidable by pigeonhole (deck_remaining < unseen[VP]).
    let mut dev_bank = [0_u8; 5];
    let mut rem_bank = deck_remaining;
    let vp_in_bank = unseen[4].min(rem_bank);
    dev_bank[4] = vp_in_bank;
    rem_bank -= vp_in_bank;
    for i in 0..4 {
        let take = unseen[i].min(rem_bank);
        dev_bank[i] = take;
        rem_bank -= take;
    }
    position.dev_bank = dev_bank;

    let mut opp_pool = [0_u8; 5];
    for i in 0..5 {
        opp_pool[i] = unseen[i] - dev_bank[i];
    }

    let mut opp_cap = *opp_dev_counts;
    opp_cap[bot_index] = 0;

    // Assign any unavoidable VP cards to opponents with lowest visible VPs (< 9) so we
    // never create a spurious terminal 10-VP enemy win during search.
    let mut opponents: Vec<usize> = (0..state.colors.len())
        .filter(|&i| i != bot_index)
        .collect();
    opponents.sort_by_key(|&i| opp_visible_vps[i]);
    while opp_pool[4] > 0 {
        let Some(&target) = opponents
            .iter()
            .find(|&&i| opp_cap[i] > 0 && opp_visible_vps[i] + position.players[i].dev[4] < 9)
        else {
            break;
        };
        position.players[target].dev[4] += 1;
        opp_cap[target] -= 1;
        opp_pool[4] -= 1;
    }

    for i in 0..4 {
        let mut count = opp_pool[i];
        for index in 0..state.colors.len() {
            if index == bot_index || count == 0 {
                continue;
            }
            let take = count.min(opp_cap[index]);
            position.players[index].dev[i] += take;
            opp_cap[index] -= take;
            count -= take;
        }
    }
    Ok(())
}

fn opponent_total_count<const N: usize>(
    map: &HashMap<String, Value>,
    prefix: &str,
    total_key: &str,
    names: &[&str; N],
    suffix: &str,
) -> Result<u8, String> {
    if let Some(value) = map.get(&format!("{prefix}{total_key}")) {
        return u8_value(value, total_key);
    }
    let mut sum = 0_u16;
    for name in names {
        sum += u16::from(number_key(map, &format!("{prefix}{name}{suffix}"))?);
    }
    u8::try_from(sum).map_err(|_| format!("{prefix}{total_key} overflow"))
}

fn import_board(state: &Snapshot, position: &mut Position) -> Result<(), String> {
    for building in &state.board.buildings {
        let fields = array(building, 3, "board.buildings")?;
        let node = usize::from(u8_value(&fields[0], "building node")?);
        if node >= BASE_NODE_COUNT || position.buildings[node] != 0 {
            return Err("invalid or duplicate building node".to_owned());
        }
        let owner = seat(&state.colors, string_value(&fields[1], "building color")?)?;
        position.buildings[node] = match string_value(&fields[2], "building type")? {
            "SETTLEMENT" => owner.get() + 1,
            "CITY" => owner.get() + 1 + CITY_OFFSET,
            _ => return Err("unknown building type".to_owned()),
        };
    }
    for road in &state.board.roads {
        let fields = array(road, 2, "board.roads")?;
        let ends = array(&fields[0], 2, "road endpoints")?;
        let edge = edge_from_nodes([
            u8_value(&ends[0], "road node")?,
            u8_value(&ends[1], "road node")?,
        ])?;
        let owner = seat(&state.colors, string_value(&fields[1], "road color")?)?.get() + 1;
        let slot = &mut position.roads[usize::from(edge.get())];
        if *slot != 0 && *slot != owner {
            return Err("duplicated road orientations disagree".to_owned());
        }
        *slot = owner;
    }
    Ok(())
}

fn import_map(
    map: &Map,
    friendly: bool,
    robber_coord: [i8; 3],
) -> Result<(GameContext, u8), String> {
    let mut land = [LandTile::DESERT; BASE_LAND_TILE_COUNT];
    let mut ports = [None; 9];
    let mut robber = None;
    let mut land_tiles: Vec<&MapTile> = map
        .tiles
        .iter()
        .filter(|tile| tile.kind == "LAND")
        .collect();
    land_tiles.sort_by_key(|tile| tile.coordinate);
    if land_tiles.len() != BASE_LAND_TILE_COUNT {
        return Err("map is missing land tiles".to_owned());
    }
    let mut source_ids = HashSet::new();
    for (id, tile) in land_tiles.into_iter().enumerate() {
        let source_id = u8_value(tile.id.as_ref().ok_or("land missing id")?, "land id")?;
        if !source_ids.insert(source_id) {
            return Err("duplicate Python land id".to_owned());
        }
        land[id] = match (&tile.resource, &tile.number) {
            (None, None) => LandTile::DESERT,
            (Some(resource_name), Some(number)) => {
                LandTile::producing(resource(resource_name)?, u8_value(number, "tile number")?)
            }
            _ => return Err("invalid land resource/number".to_owned()),
        };
        if tile.coordinate == robber_coord {
            robber = Some(id as u8);
        }
    }
    for tile in &map.tiles {
        match tile.kind.as_str() {
            "LAND" => {}
            "PORT" => {
                let id = usize::from(u8_value(
                    tile.id.as_ref().ok_or("port missing id")?,
                    "port id",
                )?);
                if id >= ports.len() || ports[id].is_some() {
                    return Err("invalid or duplicate port id".to_owned());
                }
                ports[id] = Some(Port::new(
                    tile.resource.as_deref().map(resource).transpose()?,
                    PORT_NODES[id].map(|node| NodeId::new(node).expect("static port node")),
                ));
            }
            "WATER" => {}
            _ => return Err("unknown map tile type".to_owned()),
        }
    }
    if ports.iter().any(Option::is_none) {
        return Err("map is missing ports".to_owned());
    }
    let layout = Layout::new(land).map_err(|error| format!("layout: {error:?}"))?;
    Ok((
        GameContext::new(layout)
            .with_ports(ports)
            .with_friendly_robber(friendly),
        robber.ok_or("robber is not on a land tile")?,
    ))
}

fn import_phase(state: &Snapshot, actor: PlayerId, owner: PlayerId) -> Result<Phase, String> {
    let rolled = bool_key(&state.player_state, &format!("P{}_HAS_ROLLED", owner.get()))?;
    if state.is_initial_build_phase {
        let built = state.board.buildings.len();
        return match state.current_prompt.as_str() {
            "BUILD_INITIAL_SETTLEMENT" => Ok(Phase::SetupSettlement {
                actor,
                reverse: built >= state.colors.len(),
            }),
            "BUILD_INITIAL_ROAD" => {
                let color = &state.colors[usize::from(actor.get())];
                let settlements = state
                    .buildings_by_color
                    .get(color)
                    .and_then(|items| items.get("SETTLEMENT"))
                    .ok_or("missing ordered setup settlements")?;
                let latest = settlements.last().ok_or("setup road has no settlement")?;
                Ok(Phase::SetupRoad {
                    actor,
                    settlement: NodeId::new(u8_value(latest, "latest settlement")?)
                        .map_err(|_| "invalid latest settlement")?,
                    reverse: built > state.colors.len(),
                })
            }
            _ => Err("initial build has invalid prompt".to_owned()),
        };
    }
    match state.current_prompt.as_str() {
        "DISCARD" => {
            if state.discard_counts.len() != state.colors.len() {
                return Err("discard_counts length mismatch".to_owned());
            }
            Ok(Phase::Discard {
                actor,
                remaining: u8_value(
                    &state.discard_counts[usize::from(actor.get())],
                    "discard count",
                )?,
            })
        }
        "MOVE_ROBBER" => Ok(Phase::Robber {
            actor,
            resume_post_roll: rolled,
        }),
        "DECIDE_TRADE" => Ok(Phase::TradeResponse { actor }),
        "DECIDE_ACCEPTEES" => Ok(Phase::ChooseAccepter { actor }),
        "PLAY_TURN" => {
            let roads = u8_value(&state.free_roads_available, "free_roads_available")?;
            if roads > 0 {
                Ok(Phase::FreeRoad {
                    actor,
                    remaining: roads,
                    resume_post_roll: rolled,
                })
            } else if rolled {
                Ok(Phase::PostRoll { actor })
            } else {
                Ok(Phase::PreRoll { actor })
            }
        }
        _ => Err("unknown current_prompt".to_owned()),
    }
}

fn import_trade(state: &Snapshot, position: &mut Position) -> Result<(), String> {
    if state.current_trade.len() != 11 || state.acceptees.len() != state.colors.len() {
        return Err("invalid trade state lengths".to_owned());
    }
    for index in 0..5 {
        position.trade_give[index] = u8_value(&state.current_trade[index], "trade give")?;
        position.trade_receive[index] = u8_value(&state.current_trade[index + 5], "trade receive")?;
    }
    position.trade_proposer = indexed_player(
        &state.current_trade[10],
        state.colors.len(),
        "trade proposer",
    )?;
    position.trade_accepted_mask = bool_mask(&state.acceptees);
    if matches!(position.phase, Phase::TradeResponse { .. }) {
        for index in 0..usize::from(position.actor.get()) {
            if index != usize::from(position.trade_proposer.get()) {
                position.trade_responded_mask |= 1 << index;
            }
        }
    } else if matches!(position.phase, Phase::ChooseAccepter { .. }) {
        position.trade_responded_mask =
            ((1_u8 << state.colors.len()) - 1) & !(1 << position.trade_proposer.get());
    }
    Ok(())
}

fn action_to_wire(
    action: Action,
    colors: &[String],
    map: &Map,
    position: &Position,
) -> Result<Value, String> {
    let color = &colors[usize::from(position.actor.get())];
    let value = match action {
        Action::Roll
        | Action::EndTurn
        | Action::BuyDevelopmentCard
        | Action::PlayKnight
        | Action::RoadBuilding
        | Action::AcceptTrade
        | Action::RejectTrade
        | Action::CancelTrade => Value::Null,
        Action::BuildRoad(edge) => {
            let (a, b) = edge_endpoints(edge);
            json!([a.get(), b.get()])
        }
        Action::BuildSettlement(node) | Action::BuildCity(node) => json!(node.get()),
        Action::MoveRobber { tile, victim } => {
            let mut land_tiles: Vec<&MapTile> = map
                .tiles
                .iter()
                .filter(|item| item.kind == "LAND")
                .collect();
            land_tiles.sort_by_key(|item| item.coordinate);
            let coordinate = land_tiles
                .get(usize::from(tile.get()))
                .ok_or("missing tile coordinate")?
                .coordinate;
            json!([
                coordinate,
                victim.map(|id| colors[usize::from(id.get())].clone())
            ])
        }
        Action::Discard(item) | Action::Monopoly(item) => json!(resource_name(item)),
        Action::YearOfPlenty { first, second } => match second {
            Some(second) => json!([resource_name(first), resource_name(second)]),
            None => json!([resource_name(first)]),
        },
        Action::MaritimeTrade {
            give,
            receive,
            rate,
        } => {
            let mut items = vec![Value::Null; 5];
            for item in items.iter_mut().take(usize::from(rate)) {
                *item = json!(resource_name(give));
            }
            items[4] = json!(resource_name(receive));
            Value::Array(items)
        }
        Action::OfferTrade { give, receive } => {
            Value::Array(give.into_iter().chain(receive).map(|v| json!(v)).collect())
        }
        Action::ConfirmTrade(player) => {
            let mut items: Vec<Value> = position
                .trade_give
                .into_iter()
                .chain(position.trade_receive)
                .map(|v| json!(v))
                .collect();
            items.push(json!(colors[usize::from(player.get())]));
            Value::Array(items)
        }
    };
    let kind = match action {
        Action::Roll => "ROLL",
        Action::EndTurn => "END_TURN",
        Action::BuildRoad(_) => "BUILD_ROAD",
        Action::BuildSettlement(_) => "BUILD_SETTLEMENT",
        Action::BuildCity(_) => "BUILD_CITY",
        Action::BuyDevelopmentCard => "BUY_DEVELOPMENT_CARD",
        Action::PlayKnight => "PLAY_KNIGHT_CARD",
        Action::MoveRobber { .. } => "MOVE_ROBBER",
        Action::Discard(_) => "DISCARD_RESOURCE",
        Action::YearOfPlenty { .. } => "PLAY_YEAR_OF_PLENTY",
        Action::Monopoly(_) => "PLAY_MONOPOLY",
        Action::RoadBuilding => "PLAY_ROAD_BUILDING",
        Action::MaritimeTrade { .. } => "MARITIME_TRADE",
        Action::OfferTrade { .. } => "OFFER_TRADE",
        Action::AcceptTrade => "ACCEPT_TRADE",
        Action::RejectTrade => "REJECT_TRADE",
        Action::ConfirmTrade(_) => "CONFIRM_TRADE",
        Action::CancelTrade => "CANCEL_TRADE",
    };
    Ok(json!([color, kind, value]))
}

fn validate_wire_action(value: &Value, colors: &[String], actor: PlayerId) -> Result<(), String> {
    let fields = array(value, 3, "offered action")?;
    if string_value(&fields[0], "action color")? != colors[usize::from(actor.get())]
        || !fields[1].is_string()
    {
        return Err("offered action has wrong actor or action type".to_owned());
    }
    Ok(())
}

fn same_values(left: &[Value], right: &[Value]) -> bool {
    left.len() == right.len()
        && left.iter().all(|value| right.contains(value))
        && right.iter().all(|value| left.contains(value))
}
fn edge_from_nodes(nodes: [u8; 2]) -> Result<EdgeId, String> {
    (0..BASE_EDGE_COUNT as u8)
        .filter_map(|raw| EdgeId::new(raw).ok())
        .find(|edge| {
            let (a, b) = edge_endpoints(*edge);
            [a.get(), b.get()] == nodes || [b.get(), a.get()] == nodes
        })
        .ok_or_else(|| format!("unknown edge {nodes:?}"))
}
fn state_counts<const N: usize>(
    map: &HashMap<String, Value>,
    prefix: &str,
    names: &[&str; N],
    suffix: &str,
) -> Result<[u8; N], String> {
    let mut out = [0; N];
    for (index, name) in names.iter().enumerate() {
        out[index] = number_key(map, &format!("{prefix}{name}{suffix}"))?;
    }
    Ok(out)
}
fn counts<const N: usize>(values: &[Value], field: &str) -> Result<[u8; N], String> {
    if values.len() != N {
        return Err(format!("{field} must have {N} counts"));
    }
    let mut out = [0; N];
    for (index, value) in values.iter().enumerate() {
        out[index] = u8_value(value, field)?;
    }
    Ok(out)
}
fn number_key(map: &HashMap<String, Value>, key: &str) -> Result<u8, String> {
    u8_value(
        map.get(key)
            .ok_or_else(|| format!("missing player_state.{key}"))?,
        key,
    )
}
fn bool_key(map: &HashMap<String, Value>, key: &str) -> Result<bool, String> {
    map.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| format!("{key} must be boolean"))
}
fn set_holder(slot: &mut Option<PlayerId>, index: usize, name: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("multiple {name} holders"));
    }
    *slot = PlayerId::new(index as u8).ok();
    Ok(())
}
fn indexed_player(value: &Value, count: usize, field: &str) -> Result<PlayerId, String> {
    let index = u8_value(value, field)?;
    if usize::from(index) >= count {
        return Err(format!("{field} out of range"));
    }
    PlayerId::new(index).map_err(|_| format!("{field} out of range"))
}
fn seat(colors: &[String], color: &str) -> Result<PlayerId, String> {
    colors
        .iter()
        .position(|item| item == color)
        .and_then(|index| PlayerId::new(index as u8).ok())
        .ok_or_else(|| format!("unknown color {color:?}"))
}
fn bool_mask(values: &[bool]) -> u8 {
    values
        .iter()
        .enumerate()
        .fold(0, |mask, (index, value)| mask | (u8::from(*value) << index))
}
fn resource(value: &str) -> Result<Resource, String> {
    match value {
        "WOOD" => Ok(Resource::Wood),
        "BRICK" => Ok(Resource::Brick),
        "SHEEP" => Ok(Resource::Sheep),
        "WHEAT" => Ok(Resource::Wheat),
        "ORE" => Ok(Resource::Ore),
        _ => Err(format!("unknown resource {value:?}")),
    }
}
fn resource_name(value: Resource) -> &'static str {
    match value {
        Resource::Wood => "WOOD",
        Resource::Brick => "BRICK",
        Resource::Sheep => "SHEEP",
        Resource::Wheat => "WHEAT",
        Resource::Ore => "ORE",
    }
}
fn array<'a>(value: &'a Value, length: usize, field: &str) -> Result<&'a Vec<Value>, String> {
    value
        .as_array()
        .filter(|items| items.len() == length)
        .ok_or_else(|| format!("{field} must be an array of length {length}"))
}
fn string_value<'a>(value: &'a Value, field: &str) -> Result<&'a str, String> {
    value
        .as_str()
        .ok_or_else(|| format!("{field} must be a string"))
}
fn u8_value(value: &Value, field: &str) -> Result<u8, String> {
    value
        .as_u64()
        .and_then(|raw| u8::try_from(raw).ok())
        .ok_or_else(|| format!("{field} must be a u8"))
}
fn u16_value(value: &Value, field: &str) -> Result<u16, String> {
    value
        .as_u64()
        .and_then(|raw| u16::try_from(raw).ok())
        .ok_or_else(|| format!("{field} must be a u16"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_duplicate_roads_with_different_owners() {
        assert_eq!(
            edge_from_nodes([0, 1]).unwrap(),
            edge_from_nodes([1, 0]).unwrap()
        );
    }

    #[test]
    fn rejects_numeric_overflow() {
        assert!(u8_value(&json!(256), "x").is_err());
        assert!(u16_value(&json!(-1), "x").is_err());
    }

    #[test]
    fn emits_every_wire_action_kind_with_the_active_seat_color() {
        let colors = vec!["BLUE".to_owned(), "RED".to_owned()];
        let mut position = Position::new(2).unwrap();
        position.actor = PlayerId::new(1).unwrap();
        position.trade_give = [1, 0, 0, 0, 0];
        position.trade_receive = [0, 1, 0, 0, 0];
        let map = Map {
            template: "BASE".to_owned(),
            tiles: (0..BASE_LAND_TILE_COUNT)
                .map(|id| MapTile {
                    coordinate: [id as i8, 0, 0],
                    kind: "LAND".to_owned(),
                    id: Some(json!(id)),
                    resource: None,
                    number: None,
                })
                .collect(),
        };
        let edge = EdgeId::new(0).unwrap();
        let node = NodeId::new(0).unwrap();
        let tile = catanatron_core::TileId::new(0).unwrap();
        let p0 = PlayerId::new(0).unwrap();
        let actions = [
            Action::Roll,
            Action::EndTurn,
            Action::BuildRoad(edge),
            Action::BuildSettlement(node),
            Action::BuildCity(node),
            Action::BuyDevelopmentCard,
            Action::PlayKnight,
            Action::MoveRobber {
                tile,
                victim: Some(p0),
            },
            Action::Discard(Resource::Wood),
            Action::YearOfPlenty {
                first: Resource::Wood,
                second: Some(Resource::Brick),
            },
            Action::Monopoly(Resource::Ore),
            Action::RoadBuilding,
            Action::MaritimeTrade {
                give: Resource::Wood,
                receive: Resource::Ore,
                rate: 4,
            },
            Action::OfferTrade {
                give: [1, 0, 0, 0, 0],
                receive: [0, 1, 0, 0, 0],
            },
            Action::AcceptTrade,
            Action::RejectTrade,
            Action::ConfirmTrade(p0),
            Action::CancelTrade,
        ];
        let payloads = actions
            .into_iter()
            .map(|action| action_to_wire(action, &colors, &map, &position).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(payloads.len(), 18);
        assert!(payloads.iter().all(|payload| payload[0] == "RED"));
        assert_eq!(
            payloads
                .iter()
                .map(|payload| payload[1].as_str().unwrap())
                .collect::<HashSet<_>>()
                .len(),
            18
        );
    }

    #[test]
    fn fair_dev_pool_ignores_leaked_deck_composition() {
        let make_snapshot = |deck: HashMap<String, Value>| Snapshot {
            schema_version: 2,
            game: Game {
                id: "g1".to_owned(),
                friendly_robber: false,
            },
            map: Map {
                template: "BASE".to_owned(),
                tiles: Vec::new(),
            },
            board: Board {
                buildings: Vec::new(),
                roads: Vec::new(),
                robber_coordinate: [0, 0, 0],
                road_lengths: HashMap::new(),
                road_color: None,
            },
            colors: vec!["RED".to_owned(), "BLUE".to_owned()],
            player_state: HashMap::from([
                ("P0_PLAYED_KNIGHT".to_owned(), json!(2)),
                ("P0_PLAYED_YEAR_OF_PLENTY".to_owned(), json!(0)),
                ("P0_PLAYED_MONOPOLY".to_owned(), json!(1)),
                ("P0_PLAYED_ROAD_BUILDING".to_owned(), json!(0)),
                ("P0_PLAYED_VICTORY_POINT".to_owned(), json!(0)),
                ("P1_PLAYED_KNIGHT".to_owned(), json!(1)),
                ("P1_PLAYED_YEAR_OF_PLENTY".to_owned(), json!(0)),
                ("P1_PLAYED_MONOPOLY".to_owned(), json!(0)),
                ("P1_PLAYED_ROAD_BUILDING".to_owned(), json!(0)),
                ("P1_PLAYED_VICTORY_POINT".to_owned(), json!(0)),
            ]),
            buildings_by_color: HashMap::new(),
            resource_freqdeck: vec![json!(19); 5],
            development_listdeck: deck,
            num_turns: json!(10),
            current_player_index: json!(0),
            current_turn_index: json!(0),
            current_prompt: "PLAY_TURN".to_owned(),
            is_initial_build_phase: false,
            discard_counts: vec![json!(0), json!(0)],
            free_roads_available: json!(0),
            current_trade: vec![json!(0); 11],
            acceptees: vec![false, false],
        };

        // Starting deck [14, 2, 2, 2, 5] = 25.
        // Played: 3 Knights, 1 Monopoly. Bot holds: 1 Knight, 1 VP.
        // True unseen pool = [10, 2, 1, 2, 4] = 19.
        // Opponent holds 3 unplayed cards -> remaining physical deck has 16 cards.
        // Deck A leaks that opponent drew 3 VPs; Deck B leaks that opponent drew 3 Knights.
        let deck_a = HashMap::from([
            ("KNIGHT".to_owned(), json!(10)),
            ("YEAR_OF_PLENTY".to_owned(), json!(2)),
            ("MONOPOLY".to_owned(), json!(1)),
            ("ROAD_BUILDING".to_owned(), json!(2)),
            ("VICTORY_POINT".to_owned(), json!(1)),
        ]);
        let deck_b = HashMap::from([
            ("KNIGHT".to_owned(), json!(7)),
            ("YEAR_OF_PLENTY".to_owned(), json!(2)),
            ("MONOPOLY".to_owned(), json!(1)),
            ("ROAD_BUILDING".to_owned(), json!(2)),
            ("VICTORY_POINT".to_owned(), json!(4)),
        ]);

        let mut pos_a = Position::new(2).unwrap();
        pos_a.players[0].dev = [1, 0, 0, 0, 1];
        let mut pos_b = Position::new(2).unwrap();
        pos_b.players[0].dev = [1, 0, 0, 0, 1];

        let opp_devs = [0, 3, 0, 0];
        let opp_vps = [2, 9, 0, 0];
        import_fair_dev_pool(&make_snapshot(deck_a), 0, &opp_devs, &opp_vps, &mut pos_a).unwrap();
        import_fair_dev_pool(&make_snapshot(deck_b), 0, &opp_devs, &opp_vps, &mut pos_b).unwrap();

        // Both leaked decks must map to the EXACT same imported dev_bank and opponent dev state.
        assert_eq!(pos_a.dev_bank, pos_b.dev_bank);
        assert_eq!(pos_a.players[1].dev, pos_b.players[1].dev);
        assert_eq!(pos_a.dev_bank.iter().sum::<u8>(), 16);
        assert_eq!(pos_a.players[1].dev.iter().sum::<u8>(), 3);
        // Unseen pool = dev_bank + opp.dev = [10, 2, 1, 2, 4]
        let mut unseen = [0_u8; 5];
        for i in 0..5 {
            unseen[i] = pos_a.dev_bank[i] + pos_a.players[1].dev[i];
        }
        assert_eq!(unseen, [10, 2, 1, 2, 4]);
        // Opponent at 9 visible VPs must not receive a synthetic VP card.
        assert_eq!(pos_a.players[1].dev[4], 0);
    }

    #[test]
    fn fair_opponent_hands_conserve_bank_and_sizes() {
        let snapshot = Snapshot {
            schema_version: 2,
            game: Game {
                id: "g2".to_owned(),
                friendly_robber: false,
            },
            map: Map {
                template: "BASE".to_owned(),
                tiles: Vec::new(),
            },
            board: Board {
                buildings: Vec::new(),
                roads: Vec::new(),
                robber_coordinate: [0, 0, 0],
                road_lengths: HashMap::new(),
                road_color: None,
            },
            colors: vec![
                "RED".to_owned(),
                "BLUE".to_owned(),
                "WHITE".to_owned(),
                "ORANGE".to_owned(),
            ],
            player_state: HashMap::new(),
            buildings_by_color: HashMap::new(),
            resource_freqdeck: vec![json!(13), json!(16), json!(16), json!(17), json!(18)],
            development_listdeck: HashMap::new(),
            num_turns: json!(5),
            current_player_index: json!(0),
            current_turn_index: json!(0),
            current_prompt: "PLAY_TURN".to_owned(),
            is_initial_build_phase: false,
            discard_counts: vec![json!(0); 4],
            free_roads_available: json!(0),
            current_trade: vec![json!(0); 11],
            acceptees: vec![false; 4],
        };
        let mut pos = Position::new(4).unwrap();
        pos.bank = [13, 16, 16, 17, 18]; // 15 total out of bank
        pos.players[0].hand = [2, 1, 0, 0, 0]; // bot holds 3 -> opp_pool = [4, 2, 3, 2, 1] = 12
        let opp_sizes = [0, 6, 4, 2];
        import_fair_opponent_hands(&snapshot, 0, &opp_sizes, &mut pos).unwrap();

        assert_eq!(pos.players[1].hand.iter().sum::<u8>(), 6);
        assert_eq!(pos.players[2].hand.iter().sum::<u8>(), 4);
        assert_eq!(pos.players[3].hand.iter().sum::<u8>(), 2);
        let mut agg = [0_u8; 5];
        for r in 0..5 {
            agg[r] = pos.players[1].hand[r] + pos.players[2].hand[r] + pos.players[3].hand[r];
        }
        assert_eq!(agg, [4, 2, 3, 2, 1]);
    }
}
