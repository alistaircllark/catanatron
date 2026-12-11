//! QBench data model, Common Random Numbers (CRN) rollouts, variance analysis, and evaluation.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use catanatron_core::{
    apply_checked_with_context, apply_outcome_checked_with_context, draw_bounded, Action,
    ChanceKind, GameContext, Outcome, Phase, PlayerId, Position, RandomSource, Status,
    WeightedOutcome,
};
use catanatron_search::{
    derive_seed, sample_outcome, warlord_after_states, warlord_prune, warlord_q_value_with_leaf,
    warlord_value, warlord_value_with_weights, RolloutLimits, SearchRng, StreamKind, WarlordStats,
    WarlordWeights, WARLORD_DEFAULT_BEAM, WARLORD_WEIGHTS,
};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};

use crate::features::{extract_sage_features, FEATURES_VERSION, SAGE_FEATURE_COUNT};
use crate::serde_types::{ActionDto, RootReplay};

pub const QBENCH_VERSION: &str = "qbench-v1";
pub const QBENCH_V2_VERSION: &str = "qbench-v2";
pub const FULL_MENU_CAP: usize = 12;
pub const FULL_MENU_TOP_KEEP: usize = 6;

/// Deliberately broken control leaf: Warlord hand weights with `city_progress = 0` and
/// `settlement_progress = 0` (the stock-contender pathology).
pub const BROKEN_WARLORD_WEIGHTS: WarlordWeights = WarlordWeights {
    city_progress: 0.0,
    settlement_progress: 0.0,
    ..WARLORD_WEIGHTS
};

#[inline]
pub fn broken_warlord_value(
    context: &GameContext,
    position: &Position,
    player: PlayerId,
) -> f64 {
    warlord_value_with_weights(context, position, player, &BROKEN_WARLORD_WEIGHTS)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CandidateMenu {
    /// Stage 1 / v1 menu: hand's top `(k - 1)` + 1 uniformly random other pruned action.
    Top,
    /// Stage 1b / v2 menu: full `warlord_prune` menu, capped at 12
    /// (when `pruned.len() > 12`, keep hand's top 6 + 6 uniformly random others).
    Full,
}

impl CandidateMenu {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "top" => Ok(Self::Top),
            "full" => Ok(Self::Full),
            other => Err(format!("invalid menu '{other}' (expected 'top' or 'full')")),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::Full => "full",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QBenchSplit {
    Train,
    Test,
}

impl QBenchSplit {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "train" => Ok(Self::Train),
            "test" => Ok(Self::Test),
            other => Err(format!("invalid split '{other}' (expected 'train' or 'test')")),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Test => "test",
        }
    }
}

/// Derives a split-disjoint master seed so `train` and `test` never collide even with the same CLI seed.
pub fn split_master_seed(split: QBenchSplit, cli_seed: u64) -> u64 {
    let tag: u64 = match split {
        QBenchSplit::Train => 0x5452_4149_4E00_0001,
        QBenchSplit::Test => 0x5445_5354_0000_0002,
    };
    let mut x = cli_seed ^ tag;
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub fn is_initial_placement(phase: Phase) -> bool {
    matches!(
        phase,
        Phase::SetupSettlement { .. } | Phase::SetupRoad { .. }
    )
}

pub fn phase_label(phase: Phase) -> &'static str {
    match phase {
        Phase::SetupSettlement { .. } => "SetupSettlement",
        Phase::SetupRoad { .. } => "SetupRoad",
        Phase::PreRoll { .. } => "PreRoll",
        Phase::PostRoll { .. } => "PostRoll",
        Phase::Discard { .. } => "Discard",
        Phase::Robber { .. } => "Robber",
        Phase::FreeRoad { .. } => "FreeRoad",
        Phase::TradeResponse { .. } => "TradeResponse",
        Phase::ChooseAccepter { .. } => "ChooseAccepter",
        Phase::Chance { .. } => "Chance",
        Phase::Terminal => "Terminal",
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AfterStateFeatures {
    pub prob: f64,
    pub features: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QBenchCandidate {
    pub action: ActionDto,
    pub is_random_extra: bool,
    pub warlord_d1_score: f64,
    pub outcomes: Vec<u8>,
    pub truncations: usize,
    pub q_mean: f64,
    pub after_states: Vec<AfterStateFeatures>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QBenchRootRecord {
    pub version: String,
    pub features_version: String,
    #[serde(default)]
    pub menu: Option<CandidateMenu>,
    pub split: QBenchSplit,
    pub root_id: usize,
    pub is_initial_placement: bool,
    pub root_player: u8,
    pub turn: u16,
    pub phase: String,
    pub num_pruned_actions: usize,
    pub replay: RootReplay,
    pub rollout_base_seed: u64,
    pub rollouts_per_candidate: usize,
    pub root_features: Vec<f64>,
    pub candidates: Vec<QBenchCandidate>,
}

/// Fast deterministic depth-1 Warlord action selector (no deadline, exact parity with
/// `warlord_search(..., WarlordConfig { max_depth: 1, .. })`).
pub fn warlord_depth1_action(
    context: &GameContext,
    position: &Position,
    actions: &mut Vec<Action>,
    outcomes: &mut Vec<WeightedOutcome>,
) -> Option<Action> {
    warlord_prune(context, position, actions);
    if actions.is_empty() {
        return None;
    }
    if actions.len() == 1 {
        return Some(actions[0]);
    }
    let root_player = position.actor;
    let mut stats = WarlordStats::default();
    let mut leaf = |ctx: &GameContext, pos: &Position, p: PlayerId| warlord_value(ctx, pos, p);
    let mut best_action = actions[0];
    let mut best_score = f64::NEG_INFINITY;
    for &action in actions.iter() {
        let score = warlord_q_value_with_leaf(
            context,
            position,
            action,
            1,
            root_player,
            WARLORD_DEFAULT_BEAM,
            &mut stats,
            outcomes,
            &mut leaf,
        );
        if score.total_cmp(&best_score).is_gt() {
            best_score = score;
            best_action = action;
        }
    }
    Some(best_action)
}

#[derive(Clone, Copy, Debug)]
pub struct SelectedCandidate {
    pub action: Action,
    pub is_random_extra: bool,
    pub warlord_d1_score: f64,
}

/// Selects top `num_candidates - 1` actions by Warlord depth-1 expectimax score plus
/// 1 uniformly random other pruned action (or all pruned actions if `pruned.len() <= num_candidates`).
pub fn select_candidates(
    context: &GameContext,
    root: &Position,
    num_candidates: usize,
    rng: &mut impl RandomSource,
) -> (usize, Vec<SelectedCandidate>) {
    select_candidates_with_menu(context, root, CandidateMenu::Top, num_candidates, rng)
}

/// Selects root candidates according to `menu`:
/// - `CandidateMenu::Top`: hand's top `(num_candidates - 1)` + 1 uniformly random other action.
/// - `CandidateMenu::Full`: the full `warlord_prune` menu, capped at `FULL_MENU_CAP` (12);
///   when `pruned.len() > 12`, keeps hand's top `FULL_MENU_TOP_KEEP` (6) + 6 uniformly random
///   others sampled without replacement.
pub fn select_candidates_with_menu(
    context: &GameContext,
    root: &Position,
    menu: CandidateMenu,
    num_candidates: usize,
    rng: &mut impl RandomSource,
) -> (usize, Vec<SelectedCandidate>) {
    let mut pruned = Vec::with_capacity(64);
    warlord_prune(context, root, &mut pruned);
    let num_pruned = pruned.len();
    let root_player = root.actor;
    let mut outcomes = Vec::with_capacity(16);
    let mut stats = WarlordStats::default();
    let mut leaf = |ctx: &GameContext, pos: &Position, p: PlayerId| warlord_value(ctx, pos, p);

    let mut scored: Vec<(f64, Action)> = Vec::with_capacity(num_pruned);
    for &action in &pruned {
        let score = warlord_q_value_with_leaf(
            context,
            root,
            action,
            1,
            root_player,
            WARLORD_DEFAULT_BEAM,
            &mut stats,
            &mut outcomes,
            &mut leaf,
        );
        scored.push((score, action));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));

    let (cap, top_n) = match menu {
        CandidateMenu::Top => {
            let k = num_candidates.max(1);
            (k, k - 1)
        }
        CandidateMenu::Full => (FULL_MENU_CAP, FULL_MENU_TOP_KEEP),
    };

    if scored.len() <= cap {
        let out = scored
            .into_iter()
            .map(|(score, action)| SelectedCandidate {
                action,
                is_random_extra: false,
                warlord_d1_score: score,
            })
            .collect();
        return (num_pruned, out);
    }

    let mut out = Vec::with_capacity(cap);
    for &(score, action) in &scored[..top_n] {
        out.push(SelectedCandidate {
            action,
            is_random_extra: false,
            warlord_d1_score: score,
        });
    }
    let random_count = cap - top_n;
    let mut rest = scored[top_n..].to_vec();
    for i in 0..random_count {
        let remaining = (rest.len() - i) as u64;
        let pick = i + draw_bounded(rng, remaining).expect("non-empty rest") as usize;
        rest.swap(i, pick);
        let (score, action) = rest[i];
        out.push(SelectedCandidate {
            action,
            is_random_extra: true,
            warlord_d1_score: score,
        });
    }
    (num_pruned, out)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CrnRolloutOutcome {
    pub won: bool,
    pub truncated: bool,
    pub turns: u16,
    pub player_actions: u32,
}

/// Executes one depth-1 Warlord rollout from `(root, action)` under Common Random Numbers.
///
/// Dice, development-card draws, and robber thefts draw from three separate RNG streams
/// derived from `(rollout_base_seed, rollout_idx)`. Separating the dice stream guarantees
/// that rollout `k` sees the exact same dice sequence across every candidate action, even
/// when one candidate draws a dev card or moves the robber and another does not.
#[allow(clippy::too_many_arguments)]
pub fn run_crn_rollout(
    context: &GameContext,
    root: &Position,
    action: Action,
    root_player: PlayerId,
    rollout_base_seed: u64,
    rollout_idx: u64,
    limits: RolloutLimits,
    mut trace_dice: Option<&mut Vec<(u8, u8)>>,
) -> CrnRolloutOutcome {
    let mut pos = *root;
    let mut dice_rng =
        SearchRng::from_seed(derive_seed(rollout_base_seed, rollout_idx, 1, StreamKind::Chance));
    let mut dev_rng =
        SearchRng::from_seed(derive_seed(rollout_base_seed, rollout_idx, 2, StreamKind::Chance));
    let mut theft_rng =
        SearchRng::from_seed(derive_seed(rollout_base_seed, rollout_idx, 3, StreamKind::Chance));

    let mut actions = Vec::with_capacity(64);
    let mut outcomes = Vec::with_capacity(36);
    let mut player_actions = 1_u32;

    let actor = pos.actor;
    let first_tr = apply_checked_with_context(&mut pos, context, actor, action)
        .expect("candidate action must apply");
    match first_tr.status {
        Status::Won(winner) => {
            return CrnRolloutOutcome {
                won: winner == root_player,
                truncated: false,
                turns: pos.turns,
                player_actions,
            };
        }
        Status::Truncated(_) => {
            return CrnRolloutOutcome {
                won: false,
                truncated: true,
                turns: pos.turns,
                player_actions,
            };
        }
        Status::Decision | Status::Chance => {}
    }

    loop {
        if pos.turns >= limits.turn_limit || player_actions >= limits.action_limit {
            return CrnRolloutOutcome {
                won: false,
                truncated: true,
                turns: pos.turns,
                player_actions,
            };
        }
        let transition = match pos.phase {
            Phase::Chance { kind, .. } => {
                let outcome = match kind {
                    ChanceKind::Dice => {
                        let first = (draw_bounded(&mut dice_rng, 6).expect("d6") + 1) as u8;
                        let second = (draw_bounded(&mut dice_rng, 6).expect("d6") + 1) as u8;
                        if let Some(trace) = trace_dice.as_deref_mut() {
                            trace.push((first, second));
                        }
                        Outcome::Dice { first, second }
                    }
                    ChanceKind::DevelopmentCard => {
                        sample_outcome(&pos, &mut dev_rng, &mut outcomes)
                            .expect("dev chance outcome")
                    }
                    ChanceKind::Theft { .. } => {
                        sample_outcome(&pos, &mut theft_rng, &mut outcomes)
                            .expect("theft chance outcome")
                    }
                };
                apply_outcome_checked_with_context(&mut pos, context, outcome)
                    .expect("chance outcome must apply")
            }
            Phase::Terminal => {
                let winner = catanatron_search::winning_player(&pos);
                return CrnRolloutOutcome {
                    won: winner == Some(root_player),
                    truncated: winner.is_none(),
                    turns: pos.turns,
                    player_actions,
                };
            }
            _ => {
                let Some(next_action) =
                    warlord_depth1_action(context, &pos, &mut actions, &mut outcomes)
                else {
                    return CrnRolloutOutcome {
                        won: false,
                        truncated: true,
                        turns: pos.turns,
                        player_actions,
                    };
                };
                let actor = pos.actor;
                player_actions += 1;
                apply_checked_with_context(&mut pos, context, actor, next_action)
                    .expect("depth-1 warlord action must apply")
            }
        };

        match transition.status {
            Status::Won(winner) => {
                return CrnRolloutOutcome {
                    won: winner == root_player,
                    truncated: false,
                    turns: pos.turns,
                    player_actions,
                };
            }
            Status::Truncated(_) => {
                return CrnRolloutOutcome {
                    won: false,
                    truncated: true,
                    turns: pos.turns,
                    player_actions,
                };
            }
            Status::Decision | Status::Chance => {}
        }
    }
}

/// Extracts Sage features for each Warlord after-state of `(root, action)`.
pub fn extract_after_state_features(
    context: &GameContext,
    root: &Position,
    action: Action,
    root_player: PlayerId,
) -> Vec<AfterStateFeatures> {
    let mut after_states = Vec::with_capacity(12);
    warlord_after_states(context, root, action, &mut after_states);
    let mut feat_buf = [0.0_f64; SAGE_FEATURE_COUNT];
    after_states
        .into_iter()
        .map(|(prob, pos)| {
            extract_sage_features(context, &pos, root_player, &mut feat_buf);
            AfterStateFeatures {
                prob,
                features: feat_buf.to_vec(),
            }
        })
        .collect()
}

/// Builds a full `QBenchRootRecord` (features + CRN rollouts) for a sampled root using the v1 menu.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_root_record(
    split: QBenchSplit,
    root_id: usize,
    context: &GameContext,
    root: &Position,
    replay: RootReplay,
    num_candidates: usize,
    rollouts_per_candidate: usize,
    rollout_base_seed: u64,
    limits: RolloutLimits,
) -> QBenchRootRecord {
    evaluate_root_record_with_menu(
        split,
        root_id,
        context,
        root,
        replay,
        CandidateMenu::Top,
        num_candidates,
        rollouts_per_candidate,
        rollout_base_seed,
        limits,
    )
}

/// Builds a full `QBenchRootRecord` (features + CRN rollouts) for a sampled root with the chosen menu.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_root_record_with_menu(
    split: QBenchSplit,
    root_id: usize,
    context: &GameContext,
    root: &Position,
    replay: RootReplay,
    menu: CandidateMenu,
    num_candidates: usize,
    rollouts_per_candidate: usize,
    rollout_base_seed: u64,
    limits: RolloutLimits,
) -> QBenchRootRecord {
    let root_player = root.actor;
    let mut cand_rng =
        SearchRng::from_seed(derive_seed(rollout_base_seed, root_id as u64, 99, StreamKind::Policy));
    let (num_pruned_actions, selected) =
        select_candidates_with_menu(context, root, menu, num_candidates, &mut cand_rng);

    let mut root_feat_buf = [0.0_f64; SAGE_FEATURE_COUNT];
    extract_sage_features(context, root, root_player, &mut root_feat_buf);

    let mut candidates = Vec::with_capacity(selected.len());
    for sel in selected {
        let mut outcomes = Vec::with_capacity(rollouts_per_candidate);
        let mut wins = 0_usize;
        let mut truncations = 0_usize;
        for k in 0..rollouts_per_candidate {
            let res = run_crn_rollout(
                context,
                root,
                sel.action,
                root_player,
                rollout_base_seed,
                k as u64,
                limits,
                None,
            );
            if res.won {
                wins += 1;
                outcomes.push(1);
            } else {
                outcomes.push(0);
            }
            if res.truncated {
                truncations += 1;
            }
        }
        let q_mean = if rollouts_per_candidate > 0 {
            wins as f64 / rollouts_per_candidate as f64
        } else {
            0.0
        };
        let after_states = extract_after_state_features(context, root, sel.action, root_player);
        candidates.push(QBenchCandidate {
            action: ActionDto::from(sel.action),
            is_random_extra: sel.is_random_extra,
            warlord_d1_score: sel.warlord_d1_score,
            outcomes,
            truncations,
            q_mean,
            after_states,
        });
    }

    let version = match menu {
        CandidateMenu::Top => QBENCH_VERSION,
        CandidateMenu::Full => QBENCH_V2_VERSION,
    };

    QBenchRootRecord {
        version: version.to_string(),
        features_version: FEATURES_VERSION.to_string(),
        menu: Some(menu),
        split,
        root_id,
        is_initial_placement: is_initial_placement(root.phase),
        root_player: root_player.get(),
        turn: root.turns,
        phase: phase_label(root.phase).to_string(),
        num_pruned_actions,
        replay,
        rollout_base_seed,
        rollouts_per_candidate,
        root_features: root_feat_buf.to_vec(),
        candidates,
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct CrnReport {
    pub pair_count: usize,
    pub mean_se_paired: f64,
    pub mean_se_unpaired: f64,
    pub rms_se_paired: f64,
    pub rms_se_unpaired: f64,
    pub variance_ratio: f64,
    pub se_ratio: f64,
    pub mean_correlation: f64,
}

/// Computes paired vs unpaired standard errors of `Q(a_i) - Q(a_j)` across all candidate pairs.
pub fn compute_crn_report(records: &[QBenchRootRecord]) -> CrnReport {
    let mut pair_count = 0_usize;
    let mut sum_var_paired = 0.0_f64;
    let mut sum_var_unpaired = 0.0_f64;
    let mut sum_se_paired = 0.0_f64;
    let mut sum_se_unpaired = 0.0_f64;
    let mut sum_corr = 0.0_f64;
    let mut corr_count = 0_usize;

    for rec in records {
        let cands = &rec.candidates;
        for i in 0..cands.len() {
            for j in (i + 1)..cands.len() {
                let a = &cands[i].outcomes;
                let b = &cands[j].outcomes;
                let m = a.len().min(b.len());
                if m < 2 {
                    continue;
                }
                let mf = m as f64;
                let mean_a = a[..m].iter().map(|&v| f64::from(v)).sum::<f64>() / mf;
                let mean_b = b[..m].iter().map(|&v| f64::from(v)).sum::<f64>() / mf;
                let mean_d = mean_a - mean_b;

                let mut ss_a = 0.0_f64;
                let mut ss_b = 0.0_f64;
                let mut ss_d = 0.0_f64;
                let mut s_ab = 0.0_f64;
                for k in 0..m {
                    let xa = f64::from(a[k]) - mean_a;
                    let xb = f64::from(b[k]) - mean_b;
                    let xd = (f64::from(a[k]) - f64::from(b[k])) - mean_d;
                    ss_a += xa * xa;
                    ss_b += xb * xb;
                    ss_d += xd * xd;
                    s_ab += xa * xb;
                }
                let denom = (m - 1) as f64;
                let var_a = ss_a / denom;
                let var_b = ss_b / denom;
                let var_d = ss_d / denom;

                let se2_paired = var_d / mf;
                let se2_unpaired = (var_a + var_b) / mf;

                pair_count += 1;
                sum_var_paired += se2_paired;
                sum_var_unpaired += se2_unpaired;
                sum_se_paired += se2_paired.sqrt();
                sum_se_unpaired += se2_unpaired.sqrt();

                if var_a > 0.0 && var_b > 0.0 {
                    sum_corr += (s_ab / denom) / (var_a * var_b).sqrt();
                    corr_count += 1;
                }
            }
        }
    }

    let pf = pair_count.max(1) as f64;
    let variance_ratio = if sum_var_unpaired > 0.0 {
        sum_var_paired / sum_var_unpaired
    } else {
        1.0
    };
    CrnReport {
        pair_count,
        mean_se_paired: sum_se_paired / pf,
        mean_se_unpaired: sum_se_unpaired / pf,
        rms_se_paired: (sum_var_paired / pf).sqrt(),
        rms_se_unpaired: (sum_var_unpaired / pf).sqrt(),
        variance_ratio,
        se_ratio: variance_ratio.sqrt(),
        mean_correlation: if corr_count > 0 {
            sum_corr / corr_count as f64
        } else {
            0.0
        },
    }
}

/// Selects the argmax candidate under `scores` and returns `(chosen_idx, regret, top1_hit)`.
pub fn evaluate_argmax_scores(scores: &[f64], q_means: &[f64]) -> (usize, f64, f64) {
    assert!(!scores.is_empty());
    assert_eq!(scores.len(), q_means.len());

    let mut chosen = 0_usize;
    let mut best_score = scores[0];
    for (idx, &s) in scores.iter().enumerate().skip(1) {
        if s.total_cmp(&best_score).is_gt() {
            best_score = s;
            chosen = idx;
        }
    }

    let mut best_q = q_means[0];
    for &q in q_means.iter().skip(1) {
        if q > best_q {
            best_q = q;
        }
    }
    let regret = (best_q - q_means[chosen]).max(0.0);
    let top1 = if (best_q - q_means[chosen]).abs() <= 1e-12 {
        1.0
    } else {
        0.0
    };
    (chosen, regret, top1)
}

/// Exact analytical expected regret and top-1 agreement for uniform random selection over candidates.
pub fn evaluate_uniform_random(q_means: &[f64]) -> (f64, f64) {
    assert!(!q_means.is_empty());
    let mut best_q = q_means[0];
    for &q in q_means.iter().skip(1) {
        if q > best_q {
            best_q = q;
        }
    }
    let mean_q = q_means.iter().sum::<f64>() / q_means.len() as f64;
    let num_best = q_means
        .iter()
        .filter(|&&q| (best_q - q).abs() <= 1e-12)
        .count();
    (
        (best_q - mean_q).max(0.0),
        num_best as f64 / q_means.len() as f64,
    )
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct BootstrapCi {
    pub mean: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub excludes_zero: bool,
}

/// Wilson score 95% confidence interval for a binomial proportion.
pub fn wilson_ci95(wins: u64, games: u64) -> (f64, f64) {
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

pub fn paired_bootstrap_ci(diffs: &[f64], n_resamples: usize, seed: u64) -> BootstrapCi {
    if diffs.is_empty() {
        return BootstrapCi {
            mean: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            excludes_zero: false,
        };
    }
    let n = diffs.len();
    let mean = diffs.iter().sum::<f64>() / n as f64;
    let mut rng = SearchRng::from_seed(derive_seed(seed, n as u64, 777, StreamKind::Policy));
    let mut means = Vec::with_capacity(n_resamples);
    for _ in 0..n_resamples {
        let mut sum = 0.0_f64;
        for _ in 0..n {
            let idx = draw_bounded(&mut rng, n as u64).expect("non-empty") as usize;
            sum += diffs[idx];
        }
        means.push(sum / n as f64);
    }
    means.sort_by(f64::total_cmp);
    let lo_idx = ((n_resamples as f64) * 0.025).floor() as usize;
    let hi_idx = (((n_resamples as f64) * 0.975).ceil() as usize).min(n_resamples - 1);
    let ci_low = means[lo_idx];
    let ci_high = means[hi_idx];
    BootstrapCi {
        mean,
        ci_low,
        ci_high,
        excludes_zero: ci_low > 0.0 || ci_high < 0.0,
    }
}

pub fn write_qbench_jsonl_gz(path: &Path, records: &[QBenchRootRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
        }
    }
    let file =
        File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut encoder = GzEncoder::new(BufWriter::new(file), Compression::default());
    for rec in records {
        serde_json::to_writer(&mut encoder, rec)
            .map_err(|e| format!("failed to serialize record {}: {e}", rec.root_id))?;
        encoder
            .write_all(b"\n")
            .map_err(|e| format!("failed to write newline: {e}"))?;
    }
    encoder
        .finish()
        .map_err(|e| format!("failed to finish gzip stream {}: {e}", path.display()))?;
    Ok(())
}

pub fn read_qbench_jsonl_gz(path: &Path) -> Result<Vec<QBenchRootRecord>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let reader: Box<dyn BufRead> = if path.extension().and_then(|s| s.to_str()) == Some("gz") {
        Box::new(BufReader::new(GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };
    let mut records = Vec::new();
    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read error at line {}: {e}", line_idx + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: QBenchRootRecord = serde_json::from_str(&line)
            .map_err(|e| format!("JSON parse error at line {}: {e}", line_idx + 1))?;
        records.push(rec);
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use catanatron_core::{
        apply_checked_with_context, apply_outcome_checked_with_context, Phase, Status,
    };
    use catanatron_search::{
        initialize_base, warlord_search, NumberPlacement, WarlordConfig,
    };

    use super::*;
    use crate::serde_types::{position_hash, replay_root, OutcomeDto, ReplayStep};

    #[test]
    fn root_replay_reproduces_exact_position() {
        let init_master = 777;
        let init_game = 3;
        let (context, mut pos) =
            initialize_base(4, NumberPlacement::OfficialSpiral, init_master, init_game).unwrap();
        let mut chance = SearchRng::from_seed(derive_seed(init_master, init_game, 1, StreamKind::Chance));
        let mut actions = Vec::new();
        let mut outcomes = Vec::new();
        let mut steps = Vec::new();

        for _ in 0..80 {
            if matches!(pos.phase, Phase::Terminal) {
                break;
            }
            if matches!(pos.phase, Phase::Chance { .. }) {
                let outcome = sample_outcome(&pos, &mut chance, &mut outcomes).unwrap();
                apply_outcome_checked_with_context(&mut pos, &context, outcome).unwrap();
                steps.push(ReplayStep::Outcome(OutcomeDto::from(outcome)));
            } else {
                let action = warlord_depth1_action(&context, &pos, &mut actions, &mut outcomes)
                    .unwrap();
                let actor = pos.actor;
                let tr = apply_checked_with_context(&mut pos, &context, actor, action).unwrap();
                steps.push(ReplayStep::Action(ActionDto::from(action)));
                if matches!(tr.status, Status::Won(_) | Status::Truncated(_)) {
                    break;
                }
            }
        }

        let replay = RootReplay {
            map: "BASE".to_string(),
            player_count: 4,
            placement: "OfficialSpiral".to_string(),
            init_master_seed: init_master,
            init_game_index: init_game,
            steps,
            position_hash: position_hash(&pos),
        };

        // Round-trip through JSON to verify serde fidelity too.
        let json = serde_json::to_string(&replay).unwrap();
        let decoded: RootReplay = serde_json::from_str(&json).unwrap();
        let (replayed_ctx, replayed_pos) = replay_root(&decoded).unwrap();
        assert_eq!(replayed_ctx, context);
        assert_eq!(replayed_pos, pos);
    }

    #[test]
    fn crn_gives_identical_dice_across_candidates() {
        let (context, mut pos) =
            initialize_base(4, NumberPlacement::OfficialSpiral, 99, 1).unwrap();
        let mut actions = Vec::new();
        let mut outcomes = Vec::new();
        let mut chance = SearchRng::from_seed(derive_seed(99, 1, 1, StreamKind::Chance));

        // Advance into main game until we hit a position with >= 3 pruned actions.
        loop {
            if matches!(pos.phase, Phase::Chance { .. }) {
                let outcome = sample_outcome(&pos, &mut chance, &mut outcomes).unwrap();
                apply_outcome_checked_with_context(&mut pos, &context, outcome).unwrap();
                continue;
            }
            warlord_prune(&context, &pos, &mut actions);
            if !is_initial_placement(pos.phase) && actions.len() >= 3 {
                break;
            }
            let a = warlord_depth1_action(&context, &pos, &mut actions, &mut outcomes).unwrap();
            let actor = pos.actor;
            apply_checked_with_context(&mut pos, &context, actor, a).unwrap();
        }

        let candidates: Vec<Action> = actions.iter().copied().take(3).collect();
        let limits = RolloutLimits {
            turn_limit: pos.turns + 30,
            action_limit: 5000,
        };
        let mut traces: Vec<Vec<(u8, u8)>> = Vec::new();
        for &cand in &candidates {
            let mut trace = Vec::new();
            let _ = run_crn_rollout(
                &context,
                &pos,
                cand,
                pos.actor,
                12345,
                0,
                limits,
                Some(&mut trace),
            );
            assert!(trace.len() >= 10, "expected >= 10 dice rolls, got {}", trace.len());
            traces.push(trace);
        }

        let common_len = traces.iter().map(Vec::len).min().unwrap();
        assert!(common_len >= 10);
        for t in &traces[1..] {
            assert_eq!(&traces[0][..common_len], &t[..common_len]);
        }
    }

    #[test]
    fn eval_argmax_is_correct_on_synthetic_case() {
        let q_means = [0.20, 0.55, 0.40, 0.10, 0.55];
        // Picks idx 2 (score 9.0) -> regret = 0.55 - 0.40 = 0.15, top1 = 0.0
        let scores_subopt = [1.0, 4.0, 9.0, -2.0, 3.0];
        let (chosen, regret, top1) = evaluate_argmax_scores(&scores_subopt, &q_means);
        assert_eq!(chosen, 2);
        assert!((regret - 0.15).abs() < 1e-12);
        assert_eq!(top1, 0.0);

        // Picks idx 4 (tied optimal Q=0.55) -> regret = 0.0, top1 = 1.0
        let scores_opt = [1.0, 4.0, 2.0, 0.0, 8.0];
        let (chosen2, regret2, top1_2) = evaluate_argmax_scores(&scores_opt, &q_means);
        assert_eq!(chosen2, 4);
        assert!(regret2.abs() < 1e-12);
        assert_eq!(top1_2, 1.0);

        // Exact uniform random expectation: mean_q = 1.80 / 5 = 0.36 -> regret = 0.19, top1 = 2/5 = 0.4
        let (rand_regret, rand_top1) = evaluate_uniform_random(&q_means);
        assert!((rand_regret - 0.19).abs() < 1e-12);
        assert!((rand_top1 - 0.4).abs() < 1e-12);
    }

    #[test]
    fn depth1_helper_matches_warlord_search_depth1() {
        let (context, mut pos) =
            initialize_base(4, NumberPlacement::OfficialSpiral, 55, 0).unwrap();
        let mut chance = SearchRng::from_seed(derive_seed(55, 0, 1, StreamKind::Chance));
        let mut actions = Vec::new();
        let mut outcomes = Vec::new();

        for _ in 0..40 {
            if matches!(pos.phase, Phase::Terminal) {
                break;
            }
            if matches!(pos.phase, Phase::Chance { .. }) {
                let outcome = sample_outcome(&pos, &mut chance, &mut outcomes).unwrap();
                apply_outcome_checked_with_context(&mut pos, &context, outcome).unwrap();
                continue;
            }
            let fast = warlord_depth1_action(&context, &pos, &mut actions, &mut outcomes);
            let full = warlord_search(
                &context,
                &pos,
                WarlordConfig {
                    budget: Duration::from_secs(10),
                    beam: WARLORD_DEFAULT_BEAM,
                    max_depth: 1,
                },
            )
            .action;
            assert_eq!(fast, full);
            let actor = pos.actor;
            let tr = apply_checked_with_context(&mut pos, &context, actor, fast.unwrap()).unwrap();
            if matches!(tr.status, Status::Won(_) | Status::Truncated(_)) {
                break;
            }
        }
    }

    #[test]
    fn train_and_test_master_seeds_are_disjoint() {
        for s in 0..100 {
            assert_ne!(
                split_master_seed(QBenchSplit::Train, s),
                split_master_seed(QBenchSplit::Test, s)
            );
        }
    }

    #[test]
    fn full_menu_keeps_top6_plus_6_distinct_random_when_gt_12() {
        let (context, pos) =
            initialize_base(4, NumberPlacement::OfficialSpiral, 123, 0).unwrap();
        // Initial settlement placement on BASE has > 12 pruned vertices.
        let mut rng_a = SearchRng::from_seed(derive_seed(42, 0, 0, StreamKind::Policy));
        let (num_pruned, sel_a) =
            select_candidates_with_menu(&context, &pos, CandidateMenu::Full, 5, &mut rng_a);
        assert!(num_pruned > FULL_MENU_CAP, "expected > 12 pruned, got {num_pruned}");
        assert_eq!(sel_a.len(), FULL_MENU_CAP);

        // Top 6 have is_random_extra == false and descending scores.
        for i in 0..FULL_MENU_TOP_KEEP {
            assert!(!sel_a[i].is_random_extra);
            if i > 0 {
                assert!(sel_a[i - 1].warlord_d1_score >= sel_a[i].warlord_d1_score);
            }
        }
        // Remaining 6 have is_random_extra == true.
        for item in &sel_a[FULL_MENU_TOP_KEEP..] {
            assert!(item.is_random_extra);
        }
        // All 12 selected actions are distinct.
        for i in 0..sel_a.len() {
            for j in (i + 1)..sel_a.len() {
                assert_ne!(sel_a[i].action, sel_a[j].action);
            }
        }

        // Same seed is deterministic.
        let mut rng_a2 = SearchRng::from_seed(derive_seed(42, 0, 0, StreamKind::Policy));
        let (_, sel_a2) =
            select_candidates_with_menu(&context, &pos, CandidateMenu::Full, 5, &mut rng_a2);
        let actions_a: Vec<Action> = sel_a.iter().map(|c| c.action).collect();
        let actions_a2: Vec<Action> = sel_a2.iter().map(|c| c.action).collect();
        assert_eq!(actions_a, actions_a2);

        // Different seed keeps same top 6, differs in random extras.
        let mut rng_b = SearchRng::from_seed(derive_seed(999, 0, 0, StreamKind::Policy));
        let (_, sel_b) =
            select_candidates_with_menu(&context, &pos, CandidateMenu::Full, 5, &mut rng_b);
        let top_a: Vec<Action> = sel_a[..FULL_MENU_TOP_KEEP].iter().map(|c| c.action).collect();
        let top_b: Vec<Action> = sel_b[..FULL_MENU_TOP_KEEP].iter().map(|c| c.action).collect();
        assert_eq!(top_a, top_b);
        let rand_a: Vec<Action> = sel_a[FULL_MENU_TOP_KEEP..].iter().map(|c| c.action).collect();
        let rand_b: Vec<Action> = sel_b[FULL_MENU_TOP_KEEP..].iter().map(|c| c.action).collect();
        assert_ne!(rand_a, rand_b);
    }

    #[test]
    fn full_menu_keeps_all_actions_when_le_12() {
        let (context, mut pos) =
            initialize_base(4, NumberPlacement::OfficialSpiral, 123, 0).unwrap();
        let mut actions = Vec::new();
        let mut outcomes = Vec::new();
        // Place one settlement so next phase is SetupRoad (<= 3 legal actions).
        let a = warlord_depth1_action(&context, &pos, &mut actions, &mut outcomes).unwrap();
        let actor = pos.actor;
        apply_checked_with_context(&mut pos, &context, actor, a).unwrap();

        let mut rng = SearchRng::from_seed(derive_seed(7, 0, 0, StreamKind::Policy));
        let (num_pruned, selected) =
            select_candidates_with_menu(&context, &pos, CandidateMenu::Full, 5, &mut rng);
        assert!(num_pruned <= FULL_MENU_CAP && num_pruned >= 2);
        assert_eq!(selected.len(), num_pruned);
        assert!(selected.iter().all(|c| !c.is_random_extra));
    }

    #[test]
    fn broken_warlord_value_zeroes_city_and_settlement_progress() {
        let (context, mut pos) =
            initialize_base(4, NumberPlacement::OfficialSpiral, 33, 0).unwrap();
        let p0 = PlayerId::new(0).unwrap();
        // Give p0 a settlement, buildable spot via road, and resources for city+settlement progress.
        pos.buildings[10] = 1;
        pos.players[0].hand = [1, 1, 1, 2, 3]; // wood, brick, sheep, wheat, ore
        let hand_v = warlord_value(&context, &pos, p0);
        let broken_v = broken_warlord_value(&context, &pos, p0);
        // city_progress contributes 6e4 * 5/5 = 6e4; settlement_progress contributes 0 or 4e4 depending on buildable.
        assert!(
            hand_v - broken_v >= 6e4 - 1e-6,
            "expected hand ({hand_v}) > broken ({broken_v}) by at least city_progress (6e4)"
        );
    }

    #[test]
    fn wilson_ci95_matches_known_values() {
        let (lo, hi) = wilson_ci95(200, 400);
        assert!((lo - 0.4512).abs() < 1e-3, "lo={lo}");
        assert!((hi - 0.5488).abs() < 1e-3, "hi={hi}");
        let (lo0, hi0) = wilson_ci95(0, 0);
        assert_eq!((lo0, hi0), (0.0, 0.0));
    }
}
