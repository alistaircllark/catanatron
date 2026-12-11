//! Seat-rotated 4-player BASE tournament comparing Rust search agents (e.g. Warlord vs AlphaBeta).
//!
//! Reuses the 4-game block rotation harness from `alpha-depth-tournament.rs`: each block holds the
//! board and RNG seed fixed while rotating the 4 configured agents through all 4 seats.

use std::{
    collections::BTreeMap,
    env,
    process::ExitCode,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use catanatron_search::{
    initialize_base, play_agents, AgentConfig, AgentKind, NumberPlacement, RolloutLimits,
    WARLORD_DEFAULT_MAX_DEPTH,
};
use serde_json::json;

#[derive(Clone, Debug)]
struct SlotSpec {
    label: String,
    config: AgentConfig,
}

fn main() -> ExitCode {
    match run() {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn parse_slot(raw: &str, budget_ms: u64) -> Result<SlotSpec, String> {
    let (name, depth_override) = match raw.split_once(':') {
        Some((n, d)) => {
            let depth: u8 = d
                .parse()
                .map_err(|_| format!("invalid depth in agent spec: {raw}"))?;
            if depth == 0 {
                return Err(format!("depth must be positive in agent spec: {raw}"));
            }
            (n, Some(depth))
        }
        None => (raw, None),
    };
    let (kind, default_depth) = match name {
        "warlord" => (AgentKind::Warlord, WARLORD_DEFAULT_MAX_DEPTH),
        "alphabeta" => (AgentKind::AlphaBeta, 32),
        "same-turn" => (AgentKind::SameTurnAlphaBeta, 32),
        "value" => (AgentKind::ValueFunction, 1),
        "random" => (AgentKind::Random, 1),
        _ => return Err(format!("unknown agent kind: {name}")),
    };
    Ok(SlotSpec {
        label: raw.to_owned(),
        config: AgentConfig {
            kind,
            simulations: 0,
            max_depth: depth_override.unwrap_or(default_depth),
            budget: Duration::from_millis(budget_ms),
        },
    })
}

/// Wilson score 95% confidence interval for a binomial proportion.
fn wilson_ci95(wins: u64, games: u64) -> (f64, f64) {
    if games == 0 {
        return (0.0, 0.0);
    }
    let z = 1.959_963_984_540_054_f64;
    let n = games as f64;
    let p = wins as f64 / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / n) + (z2 / (4.0 * n * n))).sqrt();
    ((center - half).max(0.0), (center + half).min(1.0))
}

fn run() -> Result<serde_json::Value, String> {
    let mut args = env::args().skip(1);
    let requested_games: u64 = parse(&mut args, "GAMES", 400)?;
    let budget_ms: u64 = parse(&mut args, "BUDGET_MS", 20)?;
    let field_arg = args
        .next()
        .unwrap_or_else(|| "warlord,alphabeta,warlord,alphabeta".to_owned());
    let threads: usize = parse(&mut args, "THREADS", 1)?;
    let wall_seconds: u64 = parse(&mut args, "WALL_SECONDS", 3_600)?;

    let slots: Vec<SlotSpec> = field_arg
        .split(',')
        .map(|s| parse_slot(s.trim(), budget_ms))
        .collect::<Result<Vec<_>, _>>()?;
    if slots.len() != 4 {
        return Err("FIELD must contain exactly 4 comma-separated agents".to_owned());
    }
    if threads == 0 {
        return Err("THREADS must be >= 1".to_owned());
    }

    let started = Instant::now();
    let wall_limit = Duration::from_secs(wall_seconds);
    let next_game = AtomicU64::new(0);

    #[derive(Default)]
    struct WorkerAcc {
        wins: [u64; 4],
        seats: [[u64; 4]; 4],
        truncations: u64,
        completed_games: u64,
        total_turns: u64,
        total_actions: u64,
    }

    let worker_results: Vec<Result<WorkerAcc, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let slots = &slots;
                let next_game = &next_game;
                scope.spawn(move || -> Result<WorkerAcc, String> {
                    let mut acc = WorkerAcc::default();
                    loop {
                        if started.elapsed() >= wall_limit {
                            break;
                        }
                        let game_index = next_game.fetch_add(1, Ordering::Relaxed);
                        if game_index >= requested_games {
                            break;
                        }
                        let block = game_index / 4;
                        let rotation = (game_index % 4) as usize;
                        let (context, root) =
                            initialize_base(4, NumberPlacement::OfficialSpiral, 91, block)
                                .map_err(|error| format!("{error:?}"))?;
                        let mut agents = Vec::with_capacity(4);
                        let mut slot_at_seat = [0_usize; 4];
                        for (seat, slot_ref) in slot_at_seat.iter_mut().enumerate() {
                            let slot_idx = (seat + rotation) % 4;
                            *slot_ref = slot_idx;
                            agents.push(slots[slot_idx].config);
                        }
                        let result = play_agents(
                            &context,
                            &root,
                            &agents,
                            10_000 + block,
                            RolloutLimits::default(),
                        );
                        acc.completed_games += 1;
                        acc.total_turns += u64::from(result.turns);
                        acc.total_actions += u64::from(result.player_actions);
                        if let Some(winner) = result.winner {
                            let seat = usize::from(winner.get());
                            let slot_idx = slot_at_seat[seat];
                            acc.wins[slot_idx] += 1;
                            acc.seats[slot_idx][seat] += 1;
                        } else {
                            acc.truncations += 1;
                        }
                    }
                    Ok(acc)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("worker thread panicked"))
            .collect()
    });

    let mut wins = [0_u64; 4];
    let mut seats = [[0_u64; 4]; 4];
    let mut truncations = 0_u64;
    let mut completed_games = 0_u64;
    let mut total_turns = 0_u64;
    let mut total_actions = 0_u64;
    for res in worker_results {
        let acc = res?;
        completed_games += acc.completed_games;
        truncations += acc.truncations;
        total_turns += acc.total_turns;
        total_actions += acc.total_actions;
        for i in 0..4 {
            wins[i] += acc.wins[i];
            for s in 0..4 {
                seats[i][s] += acc.seats[i][s];
            }
        }
    }

    let slot_reports: Vec<serde_json::Value> = (0..4)
        .map(|i| {
            let rate = if completed_games > 0 {
                wins[i] as f64 / completed_games as f64
            } else {
                0.0
            };
            let (lo, hi) = wilson_ci95(wins[i], completed_games);
            json!({
                "slot": i,
                "label": slots[i].label,
                "max_depth": slots[i].config.max_depth,
                "wins": wins[i],
                "win_rate": rate,
                "ci95_wilson": [lo, hi],
                "wins_by_seat": seats[i],
            })
        })
        .collect();

    // Aggregate by distinct label (useful for 2v2 or 1v3 fields).
    let mut by_label: BTreeMap<&str, (usize, u64, [u64; 4])> = BTreeMap::new();
    for (i, slot) in slots.iter().enumerate() {
        let entry = by_label.entry(&slot.label).or_insert((0, 0, [0; 4]));
        entry.0 += 1;
        entry.1 += wins[i];
        for s in 0..4 {
            entry.2[s] += seats[i][s];
        }
    }
    let aggregate_reports: Vec<serde_json::Value> = by_label
        .into_iter()
        .map(|(label, (seat_count, label_wins, label_seats))| {
            let total_rate = if completed_games > 0 {
                label_wins as f64 / completed_games as f64
            } else {
                0.0
            };
            let (lo, hi) = wilson_ci95(label_wins, completed_games);
            json!({
                "label": label,
                "seats_in_field": seat_count,
                "fair_share": seat_count as f64 / 4.0,
                "wins": label_wins,
                "win_rate": total_rate,
                "ci95_wilson": [lo, hi],
                "per_seat_win_rate": total_rate / seat_count as f64,
                "wins_by_seat": label_seats,
            })
        })
        .collect();

    Ok(json!({
        "engine": "rust",
        "field": slots.iter().map(|s| s.label.as_str()).collect::<Vec<_>>(),
        "budget_ms_per_decision": budget_ms,
        "threads": threads,
        "requested_games": requested_games,
        "completed_games": completed_games,
        "truncations": truncations,
        "mean_turns": total_turns as f64 / completed_games.max(1) as f64,
        "mean_player_actions": total_actions as f64 / completed_games.max(1) as f64,
        "slots": slot_reports,
        "by_label": aggregate_reports,
        "elapsed_seconds": started.elapsed().as_secs_f64(),
        "wall_limit_seconds": wall_seconds,
        "design": "four-player blocks; field rotates through every seat on the same board and RNG seed",
    }))
}

fn parse<T: std::str::FromStr>(
    args: &mut impl Iterator<Item = String>,
    name: &str,
    default: T,
) -> Result<T, String> {
    match args.next() {
        Some(value) => value.parse().map_err(|_| format!("invalid {name}")),
        None => Ok(default),
    }
}
