//! Build a QBench dataset (`data/qbench_<split>.jsonl.gz`) with Common Random Numbers rollouts.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use catanatron_core::{
    apply_checked_with_context, apply_outcome_checked_with_context, draw_bounded, GameContext,
    Phase, Position, Status,
};
use catanatron_search::{
    derive_seed, initialize_base, sample_outcome, warlord_prune, warlord_search, NumberPlacement,
    RolloutLimits, SearchRng, StreamKind, WarlordConfig, WARLORD_DEFAULT_BEAM,
};
use sage::features::write_feature_names_json;
use sage::qbench::{
    compute_crn_report, evaluate_root_record_with_menu, is_initial_placement, split_master_seed,
    write_qbench_jsonl_gz, CandidateMenu, QBenchRootRecord, QBenchSplit, FULL_MENU_CAP,
    FULL_MENU_TOP_KEEP,
};
use sage::serde_types::{position_hash, ActionDto, OutcomeDto, ReplayStep, RootReplay};
use serde_json::json;

struct CliArgs {
    split: QBenchSplit,
    menu: CandidateMenu,
    roots: usize,
    candidates: usize,
    rollouts: usize,
    threads: usize,
    seed: u64,
    out: PathBuf,
    initial_frac: f64,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut split: Option<QBenchSplit> = None;
    let mut menu = CandidateMenu::Top;
    let mut roots: usize = 500;
    let mut candidates: usize = 5;
    let mut rollouts: usize = 32;
    let mut threads: usize = 8;
    let mut seed: u64 = 2026;
    let mut out: Option<PathBuf> = None;
    let mut initial_frac: f64 = 0.15;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let next_val = |args: &mut std::iter::Skip<env::Args>, flag: &str| -> Result<String, String> {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "--split" => split = Some(QBenchSplit::parse(&next_val(&mut args, "--split")?)?),
            "--menu" => menu = CandidateMenu::parse(&next_val(&mut args, "--menu")?)?,
            "--roots" => {
                roots = next_val(&mut args, "--roots")?
                    .parse()
                    .map_err(|_| "invalid --roots")?;
            }
            "--candidates" => {
                candidates = next_val(&mut args, "--candidates")?
                    .parse()
                    .map_err(|_| "invalid --candidates")?;
            }
            "--rollouts" => {
                rollouts = next_val(&mut args, "--rollouts")?
                    .parse()
                    .map_err(|_| "invalid --rollouts")?;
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
            "--out" => out = Some(PathBuf::from(next_val(&mut args, "--out")?)),
            "--initial-frac" => {
                initial_frac = next_val(&mut args, "--initial-frac")?
                    .parse()
                    .map_err(|_| "invalid --initial-frac")?;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    let split = split.ok_or("--split train|test is required")?;
    let out = out.unwrap_or_else(|| PathBuf::from(format!("data/qbench_{}.jsonl.gz", split.as_str())));
    if roots == 0 {
        return Err("--roots must be >= 1".to_string());
    }
    if candidates < 2 {
        return Err("--candidates must be >= 2".to_string());
    }
    if rollouts == 0 {
        return Err("--rollouts must be >= 1".to_string());
    }
    Ok(CliArgs {
        split,
        menu,
        roots,
        candidates,
        rollouts,
        threads: threads.max(1),
        seed,
        out,
        initial_frac: initial_frac.clamp(0.0, 1.0),
    })
}

struct SampledRoot {
    root_id: usize,
    context: GameContext,
    position: Position,
    replay: RootReplay,
    rollout_base_seed: u64,
}

/// Plays one deterministic 4p BASE game with Rust Warlord depth 2 and samples one qualifying
/// root (`pruned.len() >= 3`), either initial-placement or main-game depending on `want_initial`.
fn sample_root_from_game(
    master_seed: u64,
    game_index: u64,
    want_initial: bool,
) -> Option<(GameContext, Position, RootReplay)> {
    let (context, mut pos) =
        initialize_base(4, NumberPlacement::OfficialSpiral, master_seed, game_index).ok()?;
    let mut chance =
        SearchRng::from_seed(derive_seed(master_seed, game_index, 11, StreamKind::Chance));
    let mut pick_rng =
        SearchRng::from_seed(derive_seed(master_seed, game_index, 13, StreamKind::Policy));
    let config = WarlordConfig {
        budget: Duration::from_secs(60),
        beam: WARLORD_DEFAULT_BEAM,
        max_depth: 2,
    };
    let limits = RolloutLimits::default();

    let mut actions = Vec::with_capacity(64);
    let mut outcomes = Vec::with_capacity(36);
    let mut steps: Vec<ReplayStep> = Vec::with_capacity(512);
    let mut candidate_indices: Vec<(usize, Position)> = Vec::new();
    let mut player_actions = 0_u32;

    loop {
        if pos.turns >= limits.turn_limit || player_actions >= limits.action_limit {
            break;
        }
        if matches!(pos.phase, Phase::Terminal) {
            break;
        }
        if matches!(pos.phase, Phase::Chance { .. }) {
            let outcome = sample_outcome(&pos, &mut chance, &mut outcomes)?;
            apply_outcome_checked_with_context(&mut pos, &context, outcome).ok()?;
            steps.push(ReplayStep::Outcome(OutcomeDto::from(outcome)));
            continue;
        }

        let in_initial = is_initial_placement(pos.phase);
        if want_initial && !in_initial {
            // Done with initial placement; no need to finish the rest of the game.
            break;
        }

        warlord_prune(&context, &pos, &mut actions);
        if in_initial == want_initial && actions.len() >= 3 {
            candidate_indices.push((steps.len(), pos));
        }

        let action = if actions.len() <= 1 {
            *actions.first()?
        } else {
            warlord_search(&context, &pos, config).action?
        };
        let actor = pos.actor;
        player_actions += 1;
        let tr = apply_checked_with_context(&mut pos, &context, actor, action).ok()?;
        steps.push(ReplayStep::Action(ActionDto::from(action)));
        if matches!(tr.status, Status::Won(_) | Status::Truncated(_)) {
            break;
        }
    }

    if candidate_indices.is_empty() {
        return None;
    }
    let chosen_i = draw_bounded(&mut pick_rng, candidate_indices.len() as u64)? as usize;
    let (step_len, chosen_pos) = candidate_indices[chosen_i];
    steps.truncate(step_len);
    let replay = RootReplay {
        map: "BASE".to_string(),
        player_count: 4,
        placement: "OfficialSpiral".to_string(),
        init_master_seed: master_seed,
        init_game_index: game_index,
        steps,
        position_hash: position_hash(&chosen_pos),
    };
    Some((context, chosen_pos, replay))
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
    let wall_started = Instant::now();
    let master_seed = split_master_seed(args.split, args.seed);
    let target_initial = ((args.roots as f64) * args.initial_frac).round() as usize;
    let target_main = args.roots - target_initial;

    eprintln!(
        "[qbench-build] split={} menu={} roots={} (initial={}, main={}) candidates_arg={} (full_cap={}, full_top={}) rollouts={} threads={} cli_seed={} master_seed={:#018x}",
        args.split.as_str(),
        args.menu.as_str(),
        args.roots,
        target_initial,
        target_main,
        args.candidates,
        FULL_MENU_CAP,
        FULL_MENU_TOP_KEEP,
        args.rollouts,
        args.threads,
        args.seed,
        master_seed
    );

    // Phase 1: sample independent roots in parallel using deterministic Warlord depth-2 games.
    let sample_started = Instant::now();
    let specs: Vec<(usize, bool, u64)> = (0..args.roots)
        .map(|root_id| {
            let want_initial = root_id < target_initial;
            // Disjoint game_index space per root_id (block of 16 retries if a game ever lacks a root).
            (root_id, want_initial, (root_id as u64) * 16)
        })
        .collect();

    let next_spec = AtomicUsize::new(0);
    let sampled_slots: Mutex<Vec<Option<SampledRoot>>> =
        Mutex::new((0..args.roots).map(|_| None).collect());

    thread::scope(|s| {
        for _ in 0..args.threads {
            s.spawn(|| loop {
                let idx = next_spec.fetch_add(1, Ordering::Relaxed);
                if idx >= specs.len() {
                    break;
                }
                let (root_id, want_initial, base_game_idx) = specs[idx];
                let mut found = None;
                for offset in 0..16_u64 {
                    if let Some(res) =
                        sample_root_from_game(master_seed, base_game_idx + offset, want_initial)
                    {
                        found = Some(res);
                        break;
                    }
                }
                let (context, position, replay) =
                    found.expect("failed to sample qualifying root within 16 games");
                let rollout_base_seed =
                    master_seed.wrapping_add(((root_id as u64) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                let mut guard = sampled_slots.lock().unwrap();
                guard[root_id] = Some(SampledRoot {
                    root_id,
                    context,
                    position,
                    replay,
                    rollout_base_seed,
                });
            });
        }
    });

    let sampled_roots: Vec<SampledRoot> = sampled_slots
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.expect("all roots populated"))
        .collect();
    let sample_secs = sample_started.elapsed().as_secs_f64();
    eprintln!(
        "[qbench-build] sampled {} roots in {:.2}s; running CRN depth-1 Warlord rollouts...",
        sampled_roots.len(),
        sample_secs
    );

    // Phase 2: evaluate all roots in parallel with CRN depth-1 Warlord rollouts.
    let rollout_started = Instant::now();
    let next_root = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let records_slots: Mutex<Vec<Option<QBenchRootRecord>>> =
        Mutex::new((0..args.roots).map(|_| None).collect());
    let limits = RolloutLimits::default();
    let progress_step = (args.roots / 20).max(1);

    thread::scope(|s| {
        for _ in 0..args.threads {
            s.spawn(|| loop {
                let idx = next_root.fetch_add(1, Ordering::Relaxed);
                if idx >= sampled_roots.len() {
                    break;
                }
                let sr = &sampled_roots[idx];
                let rec = evaluate_root_record_with_menu(
                    args.split,
                    sr.root_id,
                    &sr.context,
                    &sr.position,
                    sr.replay.clone(),
                    args.menu,
                    args.candidates,
                    args.rollouts,
                    sr.rollout_base_seed,
                    limits,
                );
                {
                    let mut guard = records_slots.lock().unwrap();
                    guard[sr.root_id] = Some(rec);
                }
                let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                if done % progress_step == 0 || done == args.roots {
                    let elapsed = rollout_started.elapsed().as_secs_f64();
                    let rate = done as f64 / elapsed.max(1e-6);
                    let eta = (args.roots - done) as f64 / rate.max(1e-6);
                    eprintln!(
                        "[qbench-build] {done}/{} roots ({:.1}%, {:.2} roots/s, elapsed {:.1}s, eta {:.1}s)",
                        args.roots,
                        100.0 * done as f64 / args.roots as f64,
                        rate,
                        elapsed,
                        eta
                    );
                }
            });
        }
    });

    let records: Vec<QBenchRootRecord> = records_slots
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.expect("all records populated"))
        .collect();
    let rollout_secs = rollout_started.elapsed().as_secs_f64();

    // Write dataset and versioned feature_names.json right next to it.
    write_qbench_jsonl_gz(&args.out, &records)?;
    let feature_names_path = args.out.with_file_name("feature_names.json");
    write_feature_names_json(&feature_names_path)?;

    let total_candidates: usize = records.iter().map(|r| r.candidates.len()).sum();
    let total_rollouts: usize = records
        .iter()
        .flat_map(|r| r.candidates.iter())
        .map(|c| c.outcomes.len())
        .sum();
    let total_truncations: usize = records
        .iter()
        .flat_map(|r| r.candidates.iter())
        .map(|c| c.truncations)
        .sum();
    let initial_count = records.iter().filter(|r| r.is_initial_placement).count();
    let main_count = records.len() - initial_count;
    let capped_roots = records
        .iter()
        .filter(|r| r.candidates.len() < r.num_pruned_actions)
        .count();
    let crn = compute_crn_report(&records);
    let wall_secs = wall_started.elapsed().as_secs_f64();

    let summary = json!({
        "split": args.split.as_str(),
        "menu": args.menu.as_str(),
        "out": args.out.display().to_string(),
        "feature_names_file": feature_names_path.display().to_string(),
        "roots": records.len(),
        "initial_roots": initial_count,
        "main_roots": main_count,
        "total_candidates": total_candidates,
        "mean_candidates_per_root": total_candidates as f64 / records.len().max(1) as f64,
        "capped_roots": capped_roots,
        "rollouts_per_candidate": args.rollouts,
        "total_rollouts": total_rollouts,
        "total_truncations": total_truncations,
        "threads": args.threads,
        "cli_seed": args.seed,
        "master_seed": master_seed,
        "sample_seconds": sample_secs,
        "rollout_seconds": rollout_secs,
        "wall_seconds": wall_secs,
        "wall_ms_per_rollout": (rollout_secs * 1000.0) / total_rollouts.max(1) as f64,
        "cpu_ms_per_rollout_est": (rollout_secs * args.threads as f64 * 1000.0) / total_rollouts.max(1) as f64,
        "crn": crn,
    });
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    Ok(())
}
