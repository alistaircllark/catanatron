//! Benchmarks Rust Warlord search speed (nodes/s and ms per decision) across full 4p BASE games.

use std::{
    env,
    process::ExitCode,
    time::{Duration, Instant},
};

use catanatron_core::{
    apply_checked_with_context, apply_outcome_checked_with_context, Phase, Status,
};
use catanatron_search::{
    derive_seed, initialize_base, sample_outcome, warlord_prune, warlord_search, NumberPlacement,
    RolloutLimits, SearchRng, StreamKind, WarlordConfig, WARLORD_DEFAULT_BEAM,
};
use serde_json::json;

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

fn run() -> Result<serde_json::Value, String> {
    let mut args = env::args().skip(1);
    let games: u64 = parse(&mut args, "GAMES", 20)?;
    let max_depth: u8 = parse(&mut args, "MAX_DEPTH", 2)?;
    let budget_ms: u64 = parse(&mut args, "BUDGET_MS", 10_000)?;
    let beam: usize = parse(&mut args, "BEAM", WARLORD_DEFAULT_BEAM)?;

    let config = WarlordConfig {
        budget: Duration::from_millis(budget_ms),
        beam,
        max_depth,
    };
    let limits = RolloutLimits::default();

    let wall_started = Instant::now();
    let mut decision_ms: Vec<f64> = Vec::new();
    let mut trivial_decisions = 0_u64;
    let mut total_nodes = 0_u64;
    let mut total_leaf_evals = 0_u64;
    let mut total_chance_children = 0_u64;
    let mut total_search_secs = 0.0_f64;
    let mut depth_counts = [0_u64; 16];
    let mut completed_games = 0_u64;
    let mut truncated_games = 0_u64;
    let mut total_turns = 0_u64;

    let mut actions = Vec::with_capacity(64);
    let mut outcomes = Vec::with_capacity(36);

    for game_index in 0..games {
        let (context, mut position) =
            initialize_base(4, NumberPlacement::OfficialSpiral, 91, game_index)
                .map_err(|error| format!("{error:?}"))?;
        let mut chance =
            SearchRng::from_seed(derive_seed(10_000 + game_index, 0, 0, StreamKind::Chance));
        let mut player_actions = 0_u32;

        loop {
            if position.turns >= limits.turn_limit || player_actions >= limits.action_limit {
                truncated_games += 1;
                total_turns += u64::from(position.turns);
                break;
            }
            let transition = if matches!(position.phase, Phase::Chance { .. }) {
                let outcome =
                    sample_outcome(&position, &mut chance, &mut outcomes).expect("chance");
                apply_outcome_checked_with_context(&mut position, &context, outcome)
                    .expect("sampled outcome")
            } else {
                let actor = position.actor;
                warlord_prune(&context, &position, &mut actions);
                let action = if actions.len() <= 1 {
                    trivial_decisions += 1;
                    actions[0]
                } else {
                    let result = warlord_search(&context, &position, config);
                    let secs = result.stats.elapsed.as_secs_f64();
                    total_search_secs += secs;
                    decision_ms.push(secs * 1000.0);
                    total_nodes += result.stats.nodes;
                    total_leaf_evals += result.stats.leaf_evals;
                    total_chance_children += result.stats.chance_children;
                    let d = usize::from(result.stats.completed_depth).min(depth_counts.len() - 1);
                    depth_counts[d] += 1;
                    result.action.expect("legal warlord action")
                };
                player_actions += 1;
                apply_checked_with_context(&mut position, &context, actor, action)
                    .expect("selected action")
            };
            match transition.status {
                Status::Won(_) => {
                    completed_games += 1;
                    total_turns += u64::from(position.turns);
                    break;
                }
                Status::Truncated(_) => {
                    truncated_games += 1;
                    total_turns += u64::from(position.turns);
                    break;
                }
                Status::Decision | Status::Chance => {}
            }
        }
    }

    decision_ms.sort_by(f64::total_cmp);
    let n = decision_ms.len();
    let mean_ms = if n > 0 {
        total_search_secs * 1000.0 / n as f64
    } else {
        0.0
    };
    let percentile = |p: f64| -> f64 {
        if n == 0 {
            return 0.0;
        }
        let idx = ((n - 1) as f64 * p).round() as usize;
        decision_ms[idx.min(n - 1)]
    };

    let depth_histogram: serde_json::Map<String, serde_json::Value> = depth_counts
        .iter()
        .enumerate()
        .filter(|(_, &c)| c > 0)
        .map(|(d, &c)| (d.to_string(), json!(c)))
        .collect();

    Ok(json!({
        "engine": "rust",
        "agent": "warlord",
        "map": "BASE",
        "players": 4,
        "games": games,
        "completed_games": completed_games,
        "truncated_games": truncated_games,
        "mean_turns": total_turns as f64 / games.max(1) as f64,
        "max_depth": max_depth,
        "budget_ms": budget_ms,
        "beam": beam,
        "non_trivial_decisions": n,
        "trivial_decisions": trivial_decisions,
        "total_nodes": total_nodes,
        "total_leaf_evals": total_leaf_evals,
        "total_chance_children": total_chance_children,
        "total_search_seconds": total_search_secs,
        "wall_seconds": wall_started.elapsed().as_secs_f64(),
        "nodes_per_second": total_nodes as f64 / total_search_secs.max(1e-9),
        "leaf_evals_per_second": total_leaf_evals as f64 / total_search_secs.max(1e-9),
        "mean_ms_per_decision": mean_ms,
        "median_ms_per_decision": percentile(0.50),
        "p95_ms_per_decision": percentile(0.95),
        "p99_ms_per_decision": percentile(0.99),
        "max_ms_per_decision": percentile(1.0),
        "completed_depth_histogram": depth_histogram,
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
