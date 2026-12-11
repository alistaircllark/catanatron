//! Serializable representations of core actions, chance outcomes, and root replay prefixes.

use catanatron_core::{
    apply_checked_with_context, apply_outcome_checked_with_context, Action, ChanceKind,
    DevelopmentCard, EdgeId, GameContext, MapKind, NodeId, Outcome, Phase, PlayerId, Position,
    Resource, TileId,
};
use catanatron_search::{initialize_base, NumberPlacement};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ResourceDto {
    Wood,
    Brick,
    Sheep,
    Wheat,
    Ore,
}

impl From<Resource> for ResourceDto {
    fn from(r: Resource) -> Self {
        match r {
            Resource::Wood => Self::Wood,
            Resource::Brick => Self::Brick,
            Resource::Sheep => Self::Sheep,
            Resource::Wheat => Self::Wheat,
            Resource::Ore => Self::Ore,
        }
    }
}

impl From<ResourceDto> for Resource {
    fn from(r: ResourceDto) -> Self {
        match r {
            ResourceDto::Wood => Self::Wood,
            ResourceDto::Brick => Self::Brick,
            ResourceDto::Sheep => Self::Sheep,
            ResourceDto::Wheat => Self::Wheat,
            ResourceDto::Ore => Self::Ore,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DevelopmentCardDto {
    Knight,
    YearOfPlenty,
    Monopoly,
    RoadBuilding,
    VictoryPoint,
}

impl From<DevelopmentCard> for DevelopmentCardDto {
    fn from(c: DevelopmentCard) -> Self {
        match c {
            DevelopmentCard::Knight => Self::Knight,
            DevelopmentCard::YearOfPlenty => Self::YearOfPlenty,
            DevelopmentCard::Monopoly => Self::Monopoly,
            DevelopmentCard::RoadBuilding => Self::RoadBuilding,
            DevelopmentCard::VictoryPoint => Self::VictoryPoint,
        }
    }
}

impl From<DevelopmentCardDto> for DevelopmentCard {
    fn from(c: DevelopmentCardDto) -> Self {
        match c {
            DevelopmentCardDto::Knight => Self::Knight,
            DevelopmentCardDto::YearOfPlenty => Self::YearOfPlenty,
            DevelopmentCardDto::Monopoly => Self::Monopoly,
            DevelopmentCardDto::RoadBuilding => Self::RoadBuilding,
            DevelopmentCardDto::VictoryPoint => Self::VictoryPoint,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ActionDto {
    Roll,
    EndTurn,
    BuildRoad(u8),
    BuildSettlement(u8),
    BuildCity(u8),
    BuyDevelopmentCard,
    PlayKnight,
    MoveRobber {
        tile: u8,
        victim: Option<u8>,
    },
    Discard(ResourceDto),
    YearOfPlenty {
        first: ResourceDto,
        second: Option<ResourceDto>,
    },
    Monopoly(ResourceDto),
    RoadBuilding,
    MaritimeTrade {
        give: ResourceDto,
        receive: ResourceDto,
        rate: u8,
    },
    OfferTrade {
        give: [u8; 5],
        receive: [u8; 5],
    },
    AcceptTrade,
    RejectTrade,
    ConfirmTrade(u8),
    CancelTrade,
}

impl From<Action> for ActionDto {
    fn from(a: Action) -> Self {
        match a {
            Action::Roll => Self::Roll,
            Action::EndTurn => Self::EndTurn,
            Action::BuildRoad(e) => Self::BuildRoad(e.get()),
            Action::BuildSettlement(n) => Self::BuildSettlement(n.get()),
            Action::BuildCity(n) => Self::BuildCity(n.get()),
            Action::BuyDevelopmentCard => Self::BuyDevelopmentCard,
            Action::PlayKnight => Self::PlayKnight,
            Action::MoveRobber { tile, victim } => Self::MoveRobber {
                tile: tile.get(),
                victim: victim.map(PlayerId::get),
            },
            Action::Discard(r) => Self::Discard(r.into()),
            Action::YearOfPlenty { first, second } => Self::YearOfPlenty {
                first: first.into(),
                second: second.map(Into::into),
            },
            Action::Monopoly(r) => Self::Monopoly(r.into()),
            Action::RoadBuilding => Self::RoadBuilding,
            Action::MaritimeTrade {
                give,
                receive,
                rate,
            } => Self::MaritimeTrade {
                give: give.into(),
                receive: receive.into(),
                rate,
            },
            Action::OfferTrade { give, receive } => Self::OfferTrade { give, receive },
            Action::AcceptTrade => Self::AcceptTrade,
            Action::RejectTrade => Self::RejectTrade,
            Action::ConfirmTrade(p) => Self::ConfirmTrade(p.get()),
            Action::CancelTrade => Self::CancelTrade,
        }
    }
}

impl TryFrom<ActionDto> for Action {
    type Error = String;

    fn try_from(dto: ActionDto) -> Result<Self, Self::Error> {
        Ok(match dto {
            ActionDto::Roll => Self::Roll,
            ActionDto::EndTurn => Self::EndTurn,
            ActionDto::BuildRoad(e) => {
                Self::BuildRoad(EdgeId::new(e).map_err(|err| format!("{err}"))?)
            }
            ActionDto::BuildSettlement(n) => {
                Self::BuildSettlement(NodeId::new(n).map_err(|err| format!("{err}"))?)
            }
            ActionDto::BuildCity(n) => {
                Self::BuildCity(NodeId::new(n).map_err(|err| format!("{err}"))?)
            }
            ActionDto::BuyDevelopmentCard => Self::BuyDevelopmentCard,
            ActionDto::PlayKnight => Self::PlayKnight,
            ActionDto::MoveRobber { tile, victim } => Self::MoveRobber {
                tile: TileId::new(tile).map_err(|err| format!("{err}"))?,
                victim: victim
                    .map(|v| PlayerId::new(v).map_err(|err| format!("{err}")))
                    .transpose()?,
            },
            ActionDto::Discard(r) => Self::Discard(r.into()),
            ActionDto::YearOfPlenty { first, second } => Self::YearOfPlenty {
                first: first.into(),
                second: second.map(Into::into),
            },
            ActionDto::Monopoly(r) => Self::Monopoly(r.into()),
            ActionDto::RoadBuilding => Self::RoadBuilding,
            ActionDto::MaritimeTrade {
                give,
                receive,
                rate,
            } => Self::MaritimeTrade {
                give: give.into(),
                receive: receive.into(),
                rate,
            },
            ActionDto::OfferTrade { give, receive } => Self::OfferTrade { give, receive },
            ActionDto::AcceptTrade => Self::AcceptTrade,
            ActionDto::RejectTrade => Self::RejectTrade,
            ActionDto::ConfirmTrade(p) => {
                Self::ConfirmTrade(PlayerId::new(p).map_err(|err| format!("{err}"))?)
            }
            ActionDto::CancelTrade => Self::CancelTrade,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OutcomeDto {
    Dice { first: u8, second: u8 },
    StolenResource(ResourceDto),
    DevelopmentCard(DevelopmentCardDto),
}

impl From<Outcome> for OutcomeDto {
    fn from(o: Outcome) -> Self {
        match o {
            Outcome::Dice { first, second } => Self::Dice { first, second },
            Outcome::StolenResource(r) => Self::StolenResource(r.into()),
            Outcome::DevelopmentCard(c) => Self::DevelopmentCard(c.into()),
        }
    }
}

impl From<OutcomeDto> for Outcome {
    fn from(o: OutcomeDto) -> Self {
        match o {
            OutcomeDto::Dice { first, second } => Self::Dice { first, second },
            OutcomeDto::StolenResource(r) => Self::StolenResource(r.into()),
            OutcomeDto::DevelopmentCard(c) => Self::DevelopmentCard(c.into()),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ReplayStep {
    #[serde(rename = "A")]
    Action(ActionDto),
    #[serde(rename = "O")]
    Outcome(OutcomeDto),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RootReplay {
    pub map: String,
    pub player_count: u8,
    pub placement: String,
    pub init_master_seed: u64,
    pub init_game_index: u64,
    pub steps: Vec<ReplayStep>,
    pub position_hash: u64,
}

/// Deterministic FNV-1a hash covering every mutable field of `Position`.
pub fn position_hash(pos: &Position) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |b: u8| {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };

    feed(match pos.map {
        MapKind::Base => 0,
        MapKind::Mini => 1,
    });
    feed(pos.player_count);
    for p in &pos.players[..usize::from(pos.player_count)] {
        for &b in &p.hand {
            feed(b);
        }
        for &b in &p.dev {
            feed(b);
        }
        feed(p.eligible_dev_mask);
        feed(u8::from(p.played_dev));
        for &b in &p.pieces {
            feed(b);
        }
        feed(p.played_knights);
    }
    for &b in &pos.buildings {
        feed(b);
    }
    for &b in &pos.roads {
        feed(b);
    }
    for &b in &pos.bank {
        feed(b);
    }
    for &b in &pos.dev_bank {
        feed(b);
    }
    feed(pos.robber);
    feed(pos.actor.get());
    feed(pos.turn_owner.get());
    for b in pos.turns.to_le_bytes() {
        feed(b);
    }
    for &b in &pos.trade_give {
        feed(b);
    }
    for &b in &pos.trade_receive {
        feed(b);
    }
    feed(pos.trade_proposer.get());
    feed(pos.trade_responded_mask);
    feed(pos.trade_accepted_mask);
    for &b in &pos.longest_road_lengths {
        feed(b);
    }
    feed(pos.longest_road_holder.map_or(255, PlayerId::get));
    feed(pos.largest_army_holder.map_or(255, PlayerId::get));

    match pos.phase {
        Phase::SetupSettlement { actor, reverse } => {
            feed(1);
            feed(actor.get());
            feed(u8::from(reverse));
        }
        Phase::SetupRoad {
            actor,
            settlement,
            reverse,
        } => {
            feed(2);
            feed(actor.get());
            feed(settlement.get());
            feed(u8::from(reverse));
        }
        Phase::PreRoll { actor } => {
            feed(3);
            feed(actor.get());
        }
        Phase::PostRoll { actor } => {
            feed(4);
            feed(actor.get());
        }
        Phase::Discard { actor, remaining } => {
            feed(5);
            feed(actor.get());
            feed(remaining);
        }
        Phase::Robber {
            actor,
            resume_post_roll,
        } => {
            feed(6);
            feed(actor.get());
            feed(u8::from(resume_post_roll));
        }
        Phase::FreeRoad {
            actor,
            remaining,
            resume_post_roll,
        } => {
            feed(7);
            feed(actor.get());
            feed(remaining);
            feed(u8::from(resume_post_roll));
        }
        Phase::TradeResponse { actor } => {
            feed(8);
            feed(actor.get());
        }
        Phase::ChooseAccepter { actor } => {
            feed(9);
            feed(actor.get());
        }
        Phase::Chance { actor, kind } => {
            feed(10);
            feed(actor.get());
            match kind {
                ChanceKind::Dice => feed(1),
                ChanceKind::Theft {
                    victim,
                    resume_post_roll,
                } => {
                    feed(2);
                    feed(victim.get());
                    feed(u8::from(resume_post_roll));
                }
                ChanceKind::DevelopmentCard => feed(3),
            }
        }
        Phase::Terminal => feed(11),
    }
    h
}

pub fn replay_root(replay: &RootReplay) -> Result<(GameContext, Position), String> {
    if replay.map != "BASE" {
        return Err(format!("unsupported replay map '{}'", replay.map));
    }
    let placement = match replay.placement.as_str() {
        "OfficialSpiral" => NumberPlacement::OfficialSpiral,
        "Random" => NumberPlacement::Random,
        other => return Err(format!("unsupported placement '{other}'")),
    };
    let (context, mut pos) = initialize_base(
        replay.player_count,
        placement,
        replay.init_master_seed,
        replay.init_game_index,
    )
    .map_err(|e| format!("failed to initialize base game: {e:?}"))?;

    for (step_idx, &step) in replay.steps.iter().enumerate() {
        match step {
            ReplayStep::Action(dto) => {
                let action = Action::try_from(dto)
                    .map_err(|e| format!("invalid action at step {step_idx}: {e}"))?;
                let actor = pos.actor;
                apply_checked_with_context(&mut pos, &context, actor, action)
                    .map_err(|e| format!("failed to apply action at step {step_idx}: {e:?}"))?;
            }
            ReplayStep::Outcome(dto) => {
                let outcome = Outcome::from(dto);
                apply_outcome_checked_with_context(&mut pos, &context, outcome)
                    .map_err(|e| format!("failed to apply outcome at step {step_idx}: {e:?}"))?;
            }
        }
    }

    let actual_hash = position_hash(&pos);
    if actual_hash != replay.position_hash {
        return Err(format!(
            "replayed position hash mismatch: expected {:#018x}, got {:#018x}",
            replay.position_hash, actual_hash
        ));
    }
    Ok((context, pos))
}
