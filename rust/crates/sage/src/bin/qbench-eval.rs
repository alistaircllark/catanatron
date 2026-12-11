//! Evaluate candidate-ranking policies (`hand`, `warlord_search`, `random`, `mlp:<path>`) on QBench.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use catanatron_core::{Action, GameContext, PlayerId, Position};
use catanatron_search::{
    warlord_after_states, warlord_q_value_with_leaf, warlord_search_candidates, warlord_value,
    WarlordConfig, WarlordStats, WARLORD_DEFAULT_BEAM, WARLORD_DEFAULT_MAX_DEPTH,
};
use sage::mlp::MlpModel;
use sage::qbench::{
    compute_crn_report, evaluate_argmax_scores, evaluate_uniform_random, paired_bootstrap_ci,
    read_qbench_jsonl_gz, BootstrapCi, QBenchRootRecord,
};
use sage::serde_types::replay_root;
use serde::Serialize;
use serde_json::json;

enum EvaluatorSpec {
    Hand,
    WarlordSearch,
    Random,
    Mlp(PathBuf),
}

impl EvaluatorSpec {
    fn parse(s: &str) -> Result<Self, String> {
        if s == "hand" {
            Ok(Self::Hand)
        } else if s == "warlord_search" {
            Ok(Self::WarlordSearch)
        } else if s == "random" {
            Ok(Self::Random)
        } else if let Some(rest) = s.strip_prefix("mlp:") {
            if rest.is_empty() {
                return Err("mlp: requires a JSON file path".to_string());
            }
            Ok(Self::Mlp(PathBuf::from(rest)))
        } else {
            Err(format!(
                "invalid --evaluator '{s}' (expected hand|warlord_search|random|mlp:<path.json>)"
            ))
        }
    }

    fn label(&self) -> String {
        match self {
            Self::Hand => "hand".to_string(),
            Self::WarlordSearch => "warlord_search".to_string(),
            Self::Random => "random".to_string(),
            Self::Mlp(p) => format!("mlp:{}", p.display()),
        }
    }
}

struct CliArgs {
    data: PathBuf,
    evaluator: EvaluatorSpec,
    search_budget_ms: u64,
    bootstrap_resamples: usize,
    bench_leaf_ms: u64,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut data: Option<PathBuf> = None;
    let mut evaluator: Option<EvaluatorSpec> = None;
    let mut search_budget_ms: u64 = 5;
    let mut bootstrap_resamples: usize = 10_000;
    let mut bench_leaf_ms: u64 = 500;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let next_val = |args: &mut std::iter::Skip<env::Args>, flag: &str| -> Result<String, String> {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "--data" => data = Some(PathBuf::from(next_val(&mut args, "--data")?)),
            "--evaluator" => {
                evaluator = Some(EvaluatorSpec::parse(&next_val(&mut args, "--evaluator")?)?)
            }
            "--search-budget-ms" => {
                search_budget_ms = next_val(&mut args, "--search-budget-ms")?
                    .parse()
                    .map_err(|_| "invalid --search-budget-ms")?;
            }
            "--bootstrap" => {
                bootstrap_resamples = next_val(&mut args, "--bootstrap")?
                    .parse()
                    .map_err(|_| "invalid --bootstrap")?;
            }
            "--bench-leaf-ms" => {
                bench_leaf_ms = next_val(&mut args, "--bench-leaf-ms")?
                    .parse()
                    .map_err(|_| "invalid --bench-leaf-ms")?;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    Ok(CliArgs {
        data: data.ok_or("--data <path> is required")?,
        evaluator: evaluator.ok_or("--evaluator is required")?,
        search_budget_ms,
        bootstrap_resamples: bootstrap_resamples.max(100),
        bench_leaf_ms,
    })
}

struct ReplayedRoot {
    context: GameContext,
    position: Position,
    root_player: PlayerId,
    candidates: Vec<Action>,
    q_means: Vec<f64>,
    is_initial: bool,
}

#[derive(Serialize)]
struct SplitMetrics {
    roots: usize,
    mean_regret: f64,
    top1_agreement: f64,
    hand_mean_regret: f64,
    hand_top1_agreement: f64,
    regret_diff_vs_hand: BootstrapCi,
    top1_diff_vs_hand: BootstrapCi,
}

fn summarize_split(
    indices: &[usize],
    eval_regrets: &[f64],
    eval_top1s: &[f64],
    hand_regrets: &[f64],
    hand_top1s: &[f64],
    bootstrap: usize,
    seed: u64,
) -> SplitMetrics {
    let n = indices.len().max(1) as f64;
    let mean_regret = indices.iter().map(|&i| eval_regrets[i]).sum::<f64>() / n;
    let top1_agreement = indices.iter().map(|&i| eval_top1s[i]).sum::<f64>() / n;
    let hand_mean_regret = indices.iter().map(|&i| hand_regrets[i]).sum::<f64>() / n;
    let hand_top1_agreement = indices.iter().map(|&i| hand_top1s[i]).sum::<f64>() / n;
    let regret_diffs: Vec<f64> = indices
        .iter()
        .map(|&i| eval_regrets[i] - hand_regrets[i])
        .collect();
    let top1_diffs: Vec<f64> = indices
        .iter()
        .map(|&i| eval_top1s[i] - hand_top1s[i])
        .collect();
    SplitMetrics {
        roots: indices.len(),
        mean_regret,
        top1_agreement,
        hand_mean_regret,
        hand_top1_agreement,
        regret_diff_vs_hand: paired_bootstrap_ci(&regret_diffs, bootstrap, seed),
        top1_diff_vs_hand: paired_bootstrap_ci(&top1_diffs, bootstrap, seed ^ 0x55aa),
    }
}

fn evaluate_depth1_with_leaf<F>(
    roots: &[ReplayedRoot],
    leaf: &mut F,
) -> (Vec<f64>, Vec<f64>, u64, Duration)
where
    F: FnMut(&GameContext, &Position, PlayerId) -> f64,
{
    let started = Instant::now();
    let mut regrets = Vec::with_capacity(roots.len());
    let mut top1s = Vec::with_capacity(roots.len());
    let mut outcomes = Vec::with_capacity(16);
    let mut scores = Vec::with_capacity(8);
    let mut total_leaf_evals = 0_u64;

    for root in roots {
        scores.clear();
        let mut stats = WarlordStats::default();
        for &action in &root.candidates {
            let q = warlord_q_value_with_leaf(
                &root.context,
                &root.position,
                action,
                1,
                root.root_player,
                WARLORD_DEFAULT_BEAM,
                &mut stats,
                &mut outcomes,
                leaf,
            );
            scores.push(q);
        }
        total_leaf_evals += stats.leaf_evals;
        let (_chosen, regret, top1) = evaluate_argmax_scores(&scores, &root.q_means);
        regrets.push(regret);
        top1s.push(top1);
    }

    (regrets, top1s, total_leaf_evals, started.elapsed())
}

fn collect_after_state_leaves(roots: &[ReplayedRoot]) -> Vec<(GameContext, Position, PlayerId)> {
    let mut leaves = Vec::new();
    let mut tmp = Vec::with_capacity(12);
    for root in roots {
        for &action in &root.candidates {
            warlord_after_states(&root.context, &root.position, action, &mut tmp);
            for &(_, pos) in &tmp {
                leaves.push((root.context, pos, root.root_player));
            }
        }
    }
    leaves
}

fn bench_leaf_rate<F>(leaves: &[(GameContext, Position, PlayerId)], min_ms: u64, mut f: F) -> f64
where
    F: FnMut(&GameContext, &Position, PlayerId) -> f64,
{
    if leaves.is_empty() || min_ms == 0 {
        return 0.0;
    }
    let min_dur = Duration::from_millis(min_ms);
    let started = Instant::now();
    let mut count = 0_u64;
    let mut sink = 0.0_f64;
    while started.elapsed() < min_dur {
        for &(ref ctx, ref pos, player) in leaves {
            sink += f(ctx, pos, player);
            count += 1;
        }
    }
    std::hint::black_box(sink);
    count as f64 / started.elapsed().as_secs_f64().max(1e-9)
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
    let records: Vec<QBenchRootRecord> = read_qbench_jsonl_gz(&args.data)?;
    if records.is_empty() {
        return Err("dataset contains 0 records".to_string());
    }

    // Replay & verify every root.
    let replay_started = Instant::now();
    let mut roots = Vec::with_capacity(records.len());
    for rec in &records {
        let (context, position) = replay_root(&rec.replay)
            .map_err(|e| format!("root {} replay failed: {e}", rec.root_id))?;
        let root_player = PlayerId::new(rec.root_player)
            .map_err(|e| format!("root {} invalid root_player: {e}", rec.root_id))?;
        if position.actor != root_player {
            return Err(format!(
                "root {} actor mismatch after replay: pos.actor={}, record.root_player={}",
                rec.root_id,
                position.actor.get(),
                rec.root_player
            ));
        }
        let mut candidates = Vec::with_capacity(rec.candidates.len());
        let mut q_means = Vec::with_capacity(rec.candidates.len());
        for c in &rec.candidates {
            candidates.push(Action::try_from(c.action)?);
            q_means.push(c.q_mean);
        }
        roots.push(ReplayedRoot {
            context,
            position,
            root_player,
            candidates,
            q_means,
            is_initial: rec.is_initial_placement,
        });
    }
    let replay_ms = replay_started.elapsed().as_secs_f64() * 1000.0;
    let crn = compute_crn_report(&records);

    // Baseline: hand evaluator (depth-1 expectimax with warlord_value).
    let (hand_regrets, hand_top1s, hand_evals, _hand_elapsed) =
        evaluate_depth1_with_leaf(&roots, &mut |ctx, pos, p| warlord_value(ctx, pos, p));

    // Requested evaluator.
    let mut extra_info = json!({});
    let (eval_regrets, eval_top1s) = match &args.evaluator {
        EvaluatorSpec::Hand => {
            let leaves = collect_after_state_leaves(&roots);
            let hand_rate = bench_leaf_rate(&leaves, args.bench_leaf_ms, |ctx, pos, p| {
                warlord_value(ctx, pos, p)
            });
            extra_info = json!({
                "eval_leaf_count": hand_evals,
                "hand_leaf_evals_per_sec": hand_rate,
            });
            (hand_regrets.clone(), hand_top1s.clone())
        }
        EvaluatorSpec::Random => {
            let mut regrets = Vec::with_capacity(roots.len());
            let mut top1s = Vec::with_capacity(roots.len());
            for root in &roots {
                let (r, t1) = evaluate_uniform_random(&root.q_means);
                regrets.push(r);
                top1s.push(t1);
            }
            extra_info = json!({ "mode": "exact_uniform_expectation" });
            (regrets, top1s)
        }
        EvaluatorSpec::WarlordSearch => {
            let config = WarlordConfig {
                budget: Duration::from_millis(args.search_budget_ms),
                beam: WARLORD_DEFAULT_BEAM,
                max_depth: WARLORD_DEFAULT_MAX_DEPTH,
            };
            let started = Instant::now();
            let mut regrets = Vec::with_capacity(roots.len());
            let mut top1s = Vec::with_capacity(roots.len());
            let mut sum_depth = 0_u64;
            let mut total_nodes = 0_u64;
            let mut total_leaves = 0_u64;
            for root in &roots {
                let res = warlord_search_candidates(
                    &root.context,
                    &root.position,
                    &root.candidates,
                    config,
                );
                let chosen_action = res.action.expect("non-empty candidates");
                let chosen_idx = root
                    .candidates
                    .iter()
                    .position(|&a| a == chosen_action)
                    .expect("chosen action must be in candidates");
                let best_q = root
                    .q_means
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let regret = (best_q - root.q_means[chosen_idx]).max(0.0);
                let top1 = if (best_q - root.q_means[chosen_idx]).abs() <= 1e-12 {
                    1.0
                } else {
                    0.0
                };
                regrets.push(regret);
                top1s.push(top1);
                sum_depth += u64::from(res.stats.completed_depth);
                total_nodes += res.stats.nodes;
                total_leaves += res.stats.leaf_evals;
            }
            let secs = started.elapsed().as_secs_f64();
            extra_info = json!({
                "search_budget_ms": args.search_budget_ms,
                "mean_completed_depth": sum_depth as f64 / roots.len() as f64,
                "total_nodes": total_nodes,
                "total_leaf_evals": total_leaves,
                "search_wall_seconds": secs,
                "mean_ms_per_root": secs * 1000.0 / roots.len() as f64,
            });
            (regrets, top1s)
        }
        EvaluatorSpec::Mlp(path) => {
            let model = MlpModel::from_path(path)?;
            let mut scratch = model.make_scratch();
            let (regrets, top1s, mlp_evals, _elapsed) =
                evaluate_depth1_with_leaf(&roots, &mut |ctx, pos, p| {
                    model.eval_position(ctx, pos, p, &mut scratch)
                });
            let leaves = collect_after_state_leaves(&roots);
            let hand_rate = bench_leaf_rate(&leaves, args.bench_leaf_ms, |ctx, pos, p| {
                warlord_value(ctx, pos, p)
            });
            let mlp_rate = bench_leaf_rate(&leaves, args.bench_leaf_ms, |ctx, pos, p| {
                model.eval_position(ctx, pos, p, &mut scratch)
            });
            extra_info = json!({
                "feature_kind": format!("{:?}", model.feature_kind),
                "feature_count": model.feature_names.len(),
                "eval_leaf_count": mlp_evals,
                "mlp_leaf_evals_per_sec": mlp_rate,
                "hand_leaf_evals_per_sec": hand_rate,
                "mlp_vs_hand_cost_ratio": hand_rate / mlp_rate.max(1e-9),
            });
            (regrets, top1s)
        }
    };

    let all_idx: Vec<usize> = (0..roots.len()).collect();
    let init_idx: Vec<usize> = roots
        .iter()
        .enumerate()
        .filter(|(_, r)| r.is_initial)
        .map(|(i, _)| i)
        .collect();
    let main_idx: Vec<usize> = roots
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.is_initial)
        .map(|(i, _)| i)
        .collect();

    let overall = summarize_split(
        &all_idx,
        &eval_regrets,
        &eval_top1s,
        &hand_regrets,
        &hand_top1s,
        args.bootstrap_resamples,
        1001,
    );
    let initial_split = summarize_split(
        &init_idx,
        &eval_regrets,
        &eval_top1s,
        &hand_regrets,
        &hand_top1s,
        args.bootstrap_resamples,
        1002,
    );
    let main_split = summarize_split(
        &main_idx,
        &eval_regrets,
        &eval_top1s,
        &hand_regrets,
        &hand_top1s,
        args.bootstrap_resamples,
        1003,
    );

    let report = json!({
        "data": args.data.display().to_string(),
        "evaluator": args.evaluator.label(),
        "roots_verified": roots.len(),
        "replay_verify_ms": replay_ms,
        "crn": crn,
        "overall": overall,
        "initial_placement": initial_split,
        "main_game": main_split,
        "details": extra_info,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
