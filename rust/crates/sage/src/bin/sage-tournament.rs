//! Seat-rotated 4-player BASE tournament for Warlord agents with configurable leaves
//! (`hand`, `broken`, `mlp:<path>`) at fixed search depth with no deadline.

use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use catanatron_core::{
    apply_checked_with_context, apply_outcome_checked_with_context, Action, GameContext, Phase,
    PlayerId, Position, Status,
};
use catanatron_search::{
    derive_seed, initialize_base, sample_outcome, warlord_prune,
    warlord_search_candidates_with_leaf, warlord_value, NumberPlacement, RolloutLimits, SearchRng,
    StreamKind, WarlordConfig, WARLORD_DEFAULT_BEAM,
};
use sage::mlp::{MlpModel, MlpScratch};
use sage::qbench::{broken_warlord_value, wilson_ci95};
use serde_json::json;

#[derive(Clone)]
enum LeafKind {
    Hand,
    Broken,
    Mlp(Arc<MlpModel>),
}

#[derive(Clone)]
struct SlotSpec {
    label: String,
    kind: LeafKind,
}

enum WorkerLeaf {
    Hand,
    Broken,
    Mlp {
        model: Arc<MlpModel>,
        scratch: MlpScratch,
    },
}

impl WorkerLeaf {
    fn from_kind(kind: &LeafKind) -> Self {
        match kind {
            LeafKind::Hand => Self::Hand,
            LeafKind::Broken => Self::Broken,
            LeafKind::Mlp(model) => Self::Mlp {
                model: Arc::clone(model),
                scratch: model.make_scratch(),
            },
        }
    }

    #[inline]
    fn eval(&mut self, ctx: &GameContext, pos: &Position, player: PlayerId) -> f64 {
        match self {
            Self::Hand => warlord_value(ctx, pos, player),
            Self::Broken => broken_warlord_value(ctx, pos, player),
            Self::Mlp { model, scratch } => model.eval_position(ctx, pos, player, scratch),
        }
    }
}

struct CliArgs {
    field: Vec<SlotSpec>,
    games: u64,
    depth: u8,
    threads: usize,
    seed: u64,
}

fn parse_slot(raw: &str, mlp_cache: &mut BTreeMap<PathBuf, Arc<MlpModel>>) -> Result<SlotSpec, String> {
    let trimmed = raw.trim();
    if trimmed == "hand" {
        Ok(SlotSpec {
            label: "hand".to_string(),
            kind: LeafKind::Hand,
        })
    } else if trimmed == "broken" {
        Ok(SlotSpec {
            label: "broken".to_string(),
            kind: LeafKind::Broken,
        })
    } else if let Some(rest) = trimmed.strip_prefix("mlp:") {
        if rest.is_empty() {
            return Err("mlp: requires a JSON path".to_string());
        }
        let path = PathBuf::from(rest);
        let model = if let Some(cached) = mlp_cache.get(&path) {
            Arc::clone(cached)
        } else {
            let loaded = Arc::new(MlpModel::from_path(&path)?);
            mlp_cache.insert(path.clone(), Arc::clone(&loaded));
            loaded
        };
        Ok(SlotSpec {
            label: format!("mlp:{}", path.display()),
            kind: LeafKind::Mlp(model),
        })
    } else {
        Err(format!(
            "unknown leaf spec '{trimmed}' (expected hand|broken|mlp:<path.json>)"
        ))
    }
}

fn parse_args() -> Result<CliArgs, String> {
    let mut field_raw: Option<String> = None;
    let mut games: u64 = 400;
    let mut depth: u8 = 2;
    let mut threads: usize = 8;
    let mut seed: u64 = 91;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let next_val = |args: &mut std::iter::Skip<env::Args>, flag: &str| -> Result<String, String> {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "--field" => field_raw = Some(next_val(&mut args, "--field")?),
            "--games" => {
                games = next_val(&mut args, "--games")?
                    .parse()
                    .map_err(|_| "invalid --games")?;
            }
            "--depth" => {
                depth = next_val(&mut args, "--depth")?
                    .parse()
                    .map_err(|_| "invalid --depth")?;
            }
            "--threads" => {
                threads = next_val(&mut args, "--threads")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            "--seed" => {
                seed = next_val(&mut args, "--seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    let field_str = field_raw.ok_or("--field s0,s1,s2,s3 is required")?;
    let mut mlp_cache = BTreeMap::new();
    let field: Vec<SlotSpec> = field_str
        .split(',')
        .map(|s| parse_slot(s, &mut mlp_cache))
        .collect::<Result<Vec<_>, _>>()?;
    if field.len() != 4 {
        return Err("--field must contain exactly 4 comma-separated leaves".to_string());
    }
    if games == 0 {
        return Err("--games must be >= 1".to_string());
    }
    if depth == 0 {
        return Err("--depth must be >= 1".to_string());
    }

    Ok(CliArgs {
        field,
        games,
        depth,
        threads: threads.max(1),
        seed,
    })
}

/// Minimal cyclic rotational period of the 4-slot field so deterministic agents never
/// replay identical seatings on the same board and chance seed.
/// - `[A, A, A, A]` -> period 1
/// - `[A, B, A, B]` -> period 2 (rotations `[A, B, A, B]` and `[B, A, B, A]`)
/// - `[A, A, B, B]`, `[A, B, C, D]`, etc. -> period 4
fn rotation_period(field: &[SlotSpec]) -> u64 {
    if field[0].label == field[1].label
        && field[1].label == field[2].label
        && field[2].label == field[3].label
    {
        1
    } else if field[0].label == field[2].label && field[1].label == field[3].label {
        2
    } else {
        4
    }
}

fn play_fixed_depth_game(
    context: &GameContext,
    root: &Position,
    seat_leaves: &mut [WorkerLeaf; 4],
    depth: u8,
    chance_seed: u64,
    limits: RolloutLimits,
) -> (Option<PlayerId>, u16, u32) {
    let mut pos = *root;
    let mut chance =
        SearchRng::from_seed(derive_seed(chance_seed, 0, 0, StreamKind::Chance));
    let mut outcomes = Vec::with_capacity(36);
    let mut actions: Vec<Action> = Vec::with_capacity(64);
    let config = WarlordConfig {
        budget: Duration::ZERO,
        beam: WARLORD_DEFAULT_BEAM,
        max_depth: depth,
    };
    let mut player_actions = 0_u32;

    loop {
        if pos.turns >= limits.turn_limit || player_actions >= limits.action_limit {
            return (None, pos.turns, player_actions);
        }
        let transition = if matches!(pos.phase, Phase::Chance { .. }) {
            let outcome = sample_outcome(&pos, &mut chance, &mut outcomes).expect("chance");
            apply_outcome_checked_with_context(&mut pos, context, outcome)
                .expect("sampled outcome")
        } else {
            let actor = pos.actor;
            let seat = usize::from(actor.get());
            warlord_prune(context, &pos, &mut actions);
            let action = if actions.len() <= 1 {
                actions[0]
            } else {
                let leaf = &mut seat_leaves[seat];
                warlord_search_candidates_with_leaf(
                    context,
                    &pos,
                    &actions,
                    config,
                    false,
                    &mut |ctx, p, pl| leaf.eval(ctx, p, pl),
                )
                .action
                .expect("non-empty pruned actions")
            };
            player_actions += 1;
            apply_checked_with_context(&mut pos, context, actor, action)
                .expect("selected action")
        };

        match transition.status {
            Status::Won(winner) => return (Some(winner), pos.turns, player_actions),
            Status::Truncated(_) => return (None, pos.turns, player_actions),
            Status::Decision | Status::Chance => {}
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let period = rotation_period(&args.field);
    let started = Instant::now();
    let next_game = AtomicU64::new(0);
    let completed_counter = AtomicU64::new(0);
    let progress_step = (args.games / 10).max(1);

    eprintln!(
        "[sage-tournament] field=[{}] depth={} (no deadline) games={} rotation_period={} threads={} seed={}",
        args.field
            .iter()
            .map(|s| s.label.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        args.depth,
        args.games,
        period,
        args.threads,
        args.seed
    );

    #[derive(Default)]
    struct WorkerAcc {
        wins: [u64; 4],
        seats_won: [[u64; 4]; 4],
        seats_played: [[u64; 4]; 4],
        truncations: u64,
        completed_games: u64,
        total_turns: u64,
        total_actions: u64,
    }

    let worker_results: Vec<Result<WorkerAcc, String>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..args.threads)
            .map(|_| {
                let field = &args.field;
                let next_game = &next_game;
                let completed_counter = &completed_counter;
                scope.spawn(move || -> Result<WorkerAcc, String> {
                    let mut acc = WorkerAcc::default();
                    let limits = RolloutLimits::default();
                    let mut slot_leaves: [WorkerLeaf; 4] = [
                        WorkerLeaf::from_kind(&field[0].kind),
                        WorkerLeaf::from_kind(&field[1].kind),
                        WorkerLeaf::from_kind(&field[2].kind),
                        WorkerLeaf::from_kind(&field[3].kind),
                    ];

                    loop {
                        let game_index = next_game.fetch_add(1, Ordering::Relaxed);
                        if game_index >= args.games {
                            break;
                        }
                        let block = game_index / period;
                        let rotation = (game_index % period) as usize;
                        let (context, root) =
                            initialize_base(4, NumberPlacement::OfficialSpiral, args.seed, block)
                                .map_err(|e| format!("{e:?}"))?;

                        let mut slot_at_seat = [0_usize; 4];
                        for (seat, slot_ref) in slot_at_seat.iter_mut().enumerate() {
                            let slot_idx = (seat + rotation) % 4;
                            *slot_ref = slot_idx;
                            acc.seats_played[slot_idx][seat] += 1;
                        }

                        // Build seat-ordered leaves for this rotation (reuse slot_leaves via
                        // temporary swap so MLP scratch buffers aren't reallocated).
                        let mut seat_leaves: [WorkerLeaf; 4] = [
                            WorkerLeaf::Hand,
                            WorkerLeaf::Hand,
                            WorkerLeaf::Hand,
                            WorkerLeaf::Hand,
                        ];
                        for seat in 0..4 {
                            let slot_idx = slot_at_seat[seat];
                            std::mem::swap(&mut seat_leaves[seat], &mut slot_leaves[slot_idx]);
                        }

                        let (winner, turns, actions) = play_fixed_depth_game(
                            &context,
                            &root,
                            &mut seat_leaves,
                            args.depth,
                            10_000 + block,
                            limits,
                        );

                        // Swap leaves back into slot_leaves for reuse.
                        for seat in 0..4 {
                            let slot_idx = slot_at_seat[seat];
                            std::mem::swap(&mut seat_leaves[seat], &mut slot_leaves[slot_idx]);
                        }

                        acc.completed_games += 1;
                        acc.total_turns += u64::from(turns);
                        acc.total_actions += u64::from(actions);
                        if let Some(w) = winner {
                            let seat = usize::from(w.get());
                            let slot_idx = slot_at_seat[seat];
                            acc.wins[slot_idx] += 1;
                            acc.seats_won[slot_idx][seat] += 1;
                        } else {
                            acc.truncations += 1;
                        }

                        let done = completed_counter.fetch_add(1, Ordering::Relaxed) + 1;
                        if done % progress_step == 0 || done == args.games {
                            let elapsed = started.elapsed().as_secs_f64();
                            eprintln!(
                                "[sage-tournament] {done}/{} games ({:.1}%, {:.2} games/s, elapsed {:.1}s)",
                                args.games,
                                100.0 * done as f64 / args.games as f64,
                                done as f64 / elapsed.max(1e-6),
                                elapsed
                            );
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
    let mut seats_won = [[0_u64; 4]; 4];
    let mut seats_played = [[0_u64; 4]; 4];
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
                seats_won[i][s] += acc.seats_won[i][s];
                seats_played[i][s] += acc.seats_played[i][s];
            }
        }
    }

    let decisive_games = completed_games - truncations;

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
                "label": args.field[i].label,
                "wins": wins[i],
                "win_rate": rate,
                "ci95_wilson": [lo, hi],
                "wins_by_seat": seats_won[i],
                "played_by_seat": seats_played[i],
            })
        })
        .collect();

    let mut by_label: BTreeMap<&str, (usize, u64, [u64; 4], [u64; 4])> = BTreeMap::new();
    for (i, slot) in args.field.iter().enumerate() {
        let entry = by_label
            .entry(slot.label.as_str())
            .or_insert((0, 0, [0; 4], [0; 4]));
        entry.0 += 1;
        entry.1 += wins[i];
        for s in 0..4 {
            entry.2[s] += seats_won[i][s];
            entry.3[s] += seats_played[i][s];
        }
    }

    let aggregate_reports: Vec<serde_json::Value> = by_label
        .into_iter()
        .map(|(label, (seat_count, label_wins, label_won, label_played))| {
            let total_rate = if completed_games > 0 {
                label_wins as f64 / completed_games as f64
            } else {
                0.0
            };
            let (lo_all, hi_all) = wilson_ci95(label_wins, completed_games);
            let decisive_rate = if decisive_games > 0 {
                label_wins as f64 / decisive_games as f64
            } else {
                0.0
            };
            let (lo_dec, hi_dec) = wilson_ci95(label_wins, decisive_games);
            json!({
                "label": label,
                "seats_in_field": seat_count,
                "fair_share": seat_count as f64 / 4.0,
                "wins": label_wins,
                "win_share": total_rate,
                "ci95_wilson": [lo_all, hi_all],
                "win_share_decisive": decisive_rate,
                "ci95_wilson_decisive": [lo_dec, hi_dec],
                "per_seat_win_rate": total_rate / seat_count as f64,
                "wins_by_seat": label_won,
                "played_by_seat": label_played,
            })
        })
        .collect();

    let distinct_boards = completed_games.div_ceil(period);
    let report = json!({
        "engine": "rust",
        "search": "warlord_fixed_depth_no_deadline",
        "depth": args.depth,
        "beam": WARLORD_DEFAULT_BEAM,
        "field": args.field.iter().map(|s| s.label.as_str()).collect::<Vec<_>>(),
        "rotation_period": period,
        "distinct_boards": distinct_boards,
        "seed": args.seed,
        "threads": args.threads,
        "requested_games": args.games,
        "completed_games": completed_games,
        "decisive_games": decisive_games,
        "truncations": truncations,
        "mean_turns": total_turns as f64 / completed_games.max(1) as f64,
        "mean_player_actions": total_actions as f64 / completed_games.max(1) as f64,
        "slots": slot_reports,
        "by_label": aggregate_reports,
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
