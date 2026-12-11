//! Export v1-feature training data from Rust self-play games of mixed agent strength
//! (Rust Warlord depth 1/2 + upstream ValueFunction, WeightedRandom, Random) for G0.

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use catanatron_core::{
    apply_checked_with_context, apply_outcome_checked_with_context, draw_bounded, Phase, PlayerId,
    RandomSource, Status,
};
use catanatron_search::{
    derive_seed, initialize_base, sample_outcome, select_agent_action, AgentConfig, AgentKind,
    NumberPlacement, RolloutLimits, SearchRng, StreamKind,
};
use flate2::write::GzEncoder;
use flate2::Compression;
use sage::features::{extract_v1_features, V1_FEATURE_COUNT, V1_FEATURE_NAMES};
use sage::qbench::is_initial_placement;
use serde_json::json;

struct CliArgs {
    games: usize,
    seed: u64,
    sample_prob: f64,
    threads: usize,
    out: PathBuf,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut games: usize = 4000;
    let mut seed: u64 = 500_000;
    let mut sample_prob: f64 = 0.05;
    let mut threads: usize = 8;
    let mut out: PathBuf = PathBuf::from("data/v1_train.jsonl.gz");

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let next_val = |args: &mut std::iter::Skip<env::Args>, flag: &str| -> Result<String, String> {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "--games" => {
                games = next_val(&mut args, "--games")?
                    .parse()
                    .map_err(|_| "invalid --games")?;
            }
            "--seed" => {
                seed = next_val(&mut args, "--seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--sample-prob" => {
                sample_prob = next_val(&mut args, "--sample-prob")?
                    .parse()
                    .map_err(|_| "invalid --sample-prob")?;
            }
            "--threads" => {
                threads = next_val(&mut args, "--threads")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            "--out" => out = PathBuf::from(next_val(&mut args, "--out")?),
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(CliArgs {
        games: games.max(1),
        seed,
        sample_prob: sample_prob.clamp(0.0, 1.0),
        threads: threads.max(1),
        out,
    })
}

fn mixed_agent_pool() -> Vec<AgentConfig> {
    let mut wl_d2 = AgentConfig::new(AgentKind::Warlord);
    wl_d2.max_depth = 2;
    wl_d2.budget = Duration::from_secs(10);

    let mut wl_d1 = AgentConfig::new(AgentKind::Warlord);
    wl_d1.max_depth = 1;
    wl_d1.budget = Duration::from_secs(10);

    let vf = AgentConfig::new(AgentKind::ValueFunction);
    let wr = AgentConfig::new(AgentKind::WeightedRandom);
    let rnd = AgentConfig::new(AgentKind::Random);

    // Mixed strength pool mimicking scripts/gen_value_data.py:
    // Warlord depth 2, Warlord depth 1, upstream ValueFunction, WeightedRandom, Random.
    vec![wl_d2, wl_d2, wl_d1, wl_d1, vf, vf, wr, wr, rnd, rnd]
}

fn rand_f64(rng: &mut impl RandomSource) -> f64 {
    (rng.next_u64() >> 11) as f64 * (1.0 / ((1_u64 << 53) as f64))
}

fn play_mixed_game(
    master_seed: u64,
    game_idx: u64,
    sample_prob: f64,
    pool: &[AgentConfig],
) -> (Vec<([f32; V1_FEATURE_COUNT], u8)>, bool) {
    let mut meta_rng =
        SearchRng::from_seed(derive_seed(master_seed, game_idx, 1, StreamKind::Policy));
    let num_players: u8 = if draw_bounded(&mut meta_rng, 2).unwrap() == 0 {
        2
    } else {
        4
    };
    let mut agents = Vec::with_capacity(usize::from(num_players));
    for _ in 0..num_players {
        let pick = draw_bounded(&mut meta_rng, pool.len() as u64).unwrap() as usize;
        agents.push(pool[pick]);
    }

    let (context, mut pos) =
        initialize_base(num_players, NumberPlacement::OfficialSpiral, master_seed, game_idx)
            .expect("init base");
    let mut chance =
        SearchRng::from_seed(derive_seed(master_seed, game_idx, 2, StreamKind::Chance));
    let mut sample_rng =
        SearchRng::from_seed(derive_seed(master_seed, game_idx, 3, StreamKind::Policy));

    let limits = RolloutLimits::default();
    let mut actions = Vec::with_capacity(128);
    let mut outcomes = Vec::with_capacity(36);
    let mut snapshots: Vec<(u8, [f32; V1_FEATURE_COUNT])> = Vec::new();
    let mut feat_f64 = [0.0_f64; V1_FEATURE_COUNT];
    let mut player_actions = 0_u32;

    let winner: Option<PlayerId> = loop {
        if pos.turns >= limits.turn_limit || player_actions >= limits.action_limit {
            break None;
        }
        let transition = if matches!(pos.phase, Phase::Chance { .. }) {
            let outcome = sample_outcome(&pos, &mut chance, &mut outcomes).expect("chance");
            apply_outcome_checked_with_context(&mut pos, &context, outcome).expect("apply chance")
        } else {
            if !is_initial_placement(pos.phase) && rand_f64(&mut sample_rng) < sample_prob {
                for raw in 0..pos.player_count {
                    let seat = PlayerId::new(raw).unwrap();
                    extract_v1_features(&context, &pos, seat, &mut feat_f64);
                    let mut feat_f32 = [0.0_f32; V1_FEATURE_COUNT];
                    for i in 0..V1_FEATURE_COUNT {
                        feat_f32[i] = feat_f64[i] as f32;
                    }
                    snapshots.push((raw, feat_f32));
                }
            }
            let actor = pos.actor;
            let action = select_agent_action(
                &context,
                &pos,
                agents[usize::from(actor.get())],
                master_seed
                    .wrapping_add(game_idx.wrapping_mul(1_000_003))
                    .wrapping_add(u64::from(player_actions)),
                &mut actions,
            )
            .expect("legal action");
            player_actions += 1;
            apply_checked_with_context(&mut pos, &context, actor, action).expect("apply action")
        };

        match transition.status {
            Status::Won(w) => break Some(w),
            Status::Truncated(_) => break None,
            Status::Decision | Status::Chance => {}
        }
    };

    let Some(winner) = winner else {
        return (Vec::new(), true);
    };
    let rows = snapshots
        .into_iter()
        .map(|(seat, feats)| (feats, u8::from(seat == winner.get())))
        .collect();
    (rows, false)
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
    let started = Instant::now();
    let pool = mixed_agent_pool();

    let next_game = AtomicUsize::new(0);
    let truncated_games = AtomicUsize::new(0);
    let game_slots: Mutex<Vec<Vec<([f32; V1_FEATURE_COUNT], u8)>>> =
        Mutex::new(vec![Vec::new(); args.games]);

    thread::scope(|s| {
        for _ in 0..args.threads {
            s.spawn(|| loop {
                let g = next_game.fetch_add(1, Ordering::Relaxed);
                if g >= args.games {
                    break;
                }
                let (rows, truncated) =
                    play_mixed_game(args.seed, g as u64, args.sample_prob, &pool);
                if truncated {
                    truncated_games.fetch_add(1, Ordering::Relaxed);
                } else {
                    let mut guard = game_slots.lock().unwrap();
                    guard[g] = rows;
                }
            });
        }
    });

    if let Some(parent) = args.out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }

    let file =
        File::create(&args.out).map_err(|e| format!("failed to create {}: {e}", args.out.display()))?;
    let mut enc = GzEncoder::new(BufWriter::new(file), Compression::fast());
    let mut total_samples = 0_usize;
    let mut total_wins = 0_usize;
    let game_rows = game_slots.into_inner().unwrap();
    for rows in &game_rows {
        for (feats, y) in rows {
            total_samples += 1;
            total_wins += usize::from(*y);
            write!(enc, "{{\"x\":[").map_err(|e| format!("write error: {e}"))?;
            for (i, &v) in feats.iter().enumerate() {
                if i > 0 {
                    write!(enc, ",").map_err(|e| format!("write error: {e}"))?;
                }
                write!(enc, "{v}").map_err(|e| format!("write error: {e}"))?;
            }
            writeln!(enc, "],\"y\":{y}}}").map_err(|e| format!("write error: {e}"))?;
        }
    }
    enc.finish()
        .map_err(|e| format!("failed to finish gzip {}: {e}", args.out.display()))?;

    let names_path = args.out.with_file_name("v1_feature_names.json");
    let names_doc = json!({
        "version": "v1-features",
        "feature_count": V1_FEATURE_COUNT,
        "feature_names": V1_FEATURE_NAMES.as_slice(),
    });
    fs::write(&names_path, serde_json::to_string_pretty(&names_doc).unwrap())
        .map_err(|e| format!("failed to write {}: {e}", names_path.display()))?;

    let summary = json!({
        "out": args.out.display().to_string(),
        "feature_names_file": names_path.display().to_string(),
        "games": args.games,
        "truncated_games": truncated_games.load(Ordering::Relaxed),
        "samples": total_samples,
        "win_rate": total_wins as f64 / total_samples.max(1) as f64,
        "seed": args.seed,
        "sample_prob": args.sample_prob,
        "threads": args.threads,
        "wall_seconds": started.elapsed().as_secs_f64(),
    });
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    Ok(())
}
