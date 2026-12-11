use std::collections::BTreeMap;

use catanatron_bench::{import_state, FixtureState};
use catanatron_core::{
    building_owner, edge_endpoints_on, longest_road_length, EdgeId, PlayerId, Position,
};
use catanatron_search::{warlord_value_terms, WarlordTerms, WARLORD_WEIGHTS};
use serde::Deserialize;

const REL_TOL: f64 = 1e-9;
const ABS_TOL: f64 = 1e-9;

#[derive(Debug, Deserialize)]
struct ParityRecord {
    case_id: String,
    state: FixtureState,
    evaluations: Vec<SeatEvaluation>,
}

#[derive(Debug, Deserialize)]
struct SeatEvaluation {
    color: String,
    value: f64,
    terms: ExpectedTerms,
    player_state_longest_road_length: u8,
    board_longest_road_length: u8,
}

#[derive(Debug, Deserialize)]
struct ExpectedTerms {
    terminal: bool,
    vps: f64,
    enemy_max_vps: f64,
    production: f64,
    variety: f64,
    enemy_production: f64,
    reachable_production_0: f64,
    reachable_production_1: f64,
    buildable_nodes: f64,
    num_tiles: f64,
    hand_synergy: f64,
    plan_value: f64,
    hand_resources: f64,
    discard_penalty: f64,
    longest_road: f64,
    hand_devs: f64,
    army_size: f64,
    total: f64,
}

fn approx_eq(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= ABS_TOL + REL_TOL * expected.abs().max(actual.abs())
}

const TERM_NAMES: [&str; 16] = [
    "vps",
    "enemy_max_vps",
    "production",
    "variety",
    "enemy_production",
    "reachable_production_0",
    "reachable_production_1",
    "buildable_nodes",
    "num_tiles",
    "hand_synergy",
    "plan_value",
    "hand_resources",
    "discard_penalty",
    "longest_road",
    "hand_devs",
    "army_size",
];

fn term_pairs(actual: &WarlordTerms, expected: &ExpectedTerms) -> [(&'static str, f64, f64); 16] {
    [
        ("vps", actual.vps, expected.vps),
        (
            "enemy_max_vps",
            actual.enemy_max_vps,
            expected.enemy_max_vps,
        ),
        ("production", actual.production, expected.production),
        ("variety", actual.variety, expected.variety),
        (
            "enemy_production",
            actual.enemy_production,
            expected.enemy_production,
        ),
        (
            "reachable_production_0",
            actual.reachable_production_0,
            expected.reachable_production_0,
        ),
        (
            "reachable_production_1",
            actual.reachable_production_1,
            expected.reachable_production_1,
        ),
        (
            "buildable_nodes",
            actual.buildable_nodes,
            expected.buildable_nodes,
        ),
        ("num_tiles", actual.num_tiles, expected.num_tiles),
        ("hand_synergy", actual.hand_synergy, expected.hand_synergy),
        ("plan_value", actual.plan_value, expected.plan_value),
        (
            "hand_resources",
            actual.hand_resources,
            expected.hand_resources,
        ),
        (
            "discard_penalty",
            actual.discard_penalty,
            expected.discard_penalty,
        ),
        ("longest_road", actual.longest_road, expected.longest_road),
        ("hand_devs", actual.hand_devs, expected.hand_devs),
        ("army_size", actual.army_size, expected.army_size),
    ]
}

fn road_enters_opponent_building(position: &Position, player: PlayerId) -> bool {
    let my_road = player.get() + 1;
    (0..position.map.edge_count() as u8).any(|raw| {
        if position.roads[usize::from(raw)] != my_road {
            return false;
        }
        let edge = EdgeId::new(raw).expect("active edge");
        let (a, b) = edge_endpoints_on(position.map, edge).expect("active edge");
        [a, b].into_iter().any(|node| {
            building_owner(position.buildings[usize::from(node.get())])
                .is_some_and(|owner| owner != player)
        })
    })
}

#[derive(Default)]
struct ParitySummary {
    total_positions: usize,
    matched_positions: usize,
    excluded_positions: usize,
    total_evals: usize,
    matched_evals: usize,
    excluded_evals: usize,
    unattributed_mismatches: usize,
    max_rel_err_matched: f64,
    max_abs_err_matched: f64,
    term_mismatches_all: BTreeMap<&'static str, usize>,
    term_mismatches_unattributed: BTreeMap<&'static str, usize>,
    exclusions_by_reason: BTreeMap<&'static str, usize>,
    unattributed_examples: Vec<String>,
}

fn run_parity_check(recompute_rust_longest_road: bool) -> ParitySummary {
    let raw = include_str!("../../../tests/fixtures/warlord-value-parity.jsonl");
    let mut summary = ParitySummary::default();
    for name in TERM_NAMES {
        summary.term_mismatches_all.insert(name, 0);
        summary.term_mismatches_unattributed.insert(name, 0);
    }

    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let record: ParityRecord = serde_json::from_str(line).expect("valid parity record");
        let (context, mut position) = import_state(&record.state).expect("importable state");
        if recompute_rust_longest_road {
            for raw_seat in 0..position.player_count {
                let p = PlayerId::new(raw_seat).expect("active seat");
                position.longest_road_lengths[usize::from(raw_seat)] =
                    longest_road_length(&position, p);
            }
        }
        summary.total_positions += 1;
        let mut position_had_exclusion = false;
        let mut position_had_unattributed = false;

        for (seat_idx, eval) in record.evaluations.iter().enumerate() {
            summary.total_evals += 1;
            let player = PlayerId::new(seat_idx as u8).expect("active seat");
            let actual = warlord_value_terms(&context, &position, player, &WARLORD_WEIGHTS);
            let expected = &eval.terms;
            assert!(
                approx_eq(eval.value, expected.total),
                "Python self-check failed for {}/{}",
                record.case_id,
                eval.color
            );

            let pairs = term_pairs(&actual, expected);
            let mut bad_terms = Vec::new();
            for (name, a, e) in pairs {
                if !approx_eq(a, e) {
                    *summary.term_mismatches_all.entry(name).or_default() += 1;
                    bad_terms.push((name, a, e));
                }
            }
            let total_ok =
                actual.terminal == expected.terminal && approx_eq(actual.total, eval.value);

            if total_ok && bad_terms.is_empty() {
                summary.matched_evals += 1;
                let abs_err = (actual.total - eval.value).abs();
                let rel_err = if eval.value.abs() > 0.0 {
                    abs_err / eval.value.abs()
                } else {
                    abs_err
                };
                summary.max_abs_err_matched = summary.max_abs_err_matched.max(abs_err);
                summary.max_rel_err_matched = summary.max_rel_err_matched.max(rel_err);
                continue;
            }

            // Check if the mismatch is strictly attributable to a documented divergence on `longest_road`.
            let only_longest_road_differs = actual.terminal == expected.terminal
                && bad_terms.len() == 1
                && bad_terms[0].0 == "longest_road";

            let rust_lr = position.longest_road_lengths[seat_idx];
            let py_state_lr = eval.player_state_longest_road_length;
            let py_board_lr = eval.board_longest_road_length;
            let lr_factor = if actual.buildable_nodes == 0.0 {
                WARLORD_WEIGHTS.longest_road
            } else {
                0.1
            };
            let expected_delta = (f64::from(rust_lr) - f64::from(py_state_lr)) * lr_factor;
            let lr_delta_explains_total = approx_eq(actual.total - expected_delta, eval.value);

            if only_longest_road_differs && lr_delta_explains_total {
                let reason = if !recompute_rust_longest_road && py_board_lr != py_state_lr {
                    // Documented in rust/tools/export_fixtures.py:66-68: Python's player_state
                    // LONGEST_ROAD_LENGTH cache is not refreshed for free setup roads; Board owns
                    // the graph-derived value imported by Rust.
                    "python-stale-setup-road-cache"
                } else if recompute_rust_longest_road && rust_lr != py_board_lr {
                    if road_enters_opponent_building(&position, player) {
                        "D002-longest-road-entering-opponent-building"
                    } else {
                        "D003-longest-road-branch-undercount"
                    }
                } else if py_board_lr != py_state_lr {
                    "python-stale-setup-road-cache"
                } else {
                    ""
                };

                if !reason.is_empty() {
                    summary.excluded_evals += 1;
                    position_had_exclusion = true;
                    *summary.exclusions_by_reason.entry(reason).or_default() += 1;
                    continue;
                }
            }

            summary.unattributed_mismatches += 1;
            position_had_unattributed = true;
            for (name, _, _) in &bad_terms {
                *summary
                    .term_mismatches_unattributed
                    .entry(name)
                    .or_default() += 1;
            }
            if summary.unattributed_examples.len() < 10 {
                summary.unattributed_examples.push(format!(
                    "{}/{} (rust_lr={}, py_board_lr={}, py_state_lr={}): total actual={} expected={} bad_terms={:?}",
                    record.case_id,
                    eval.color,
                    rust_lr,
                    py_board_lr,
                    py_state_lr,
                    actual.total,
                    eval.value,
                    bad_terms
                ));
            }
        }
        if !position_had_unattributed {
            if position_had_exclusion {
                summary.excluded_positions += 1;
            } else {
                summary.matched_positions += 1;
            }
        }
    }

    summary
}

fn print_summary(label: &str, s: &ParitySummary) {
    println!("=== Warlord Value Parity ({label}) ===");
    println!(
        "Positions: {} (all-seats matched: {}, with >=1 excluded seat: {})",
        s.total_positions, s.matched_positions, s.excluded_positions
    );
    println!(
        "Evaluations: {}, Matched: {}, Excluded (documented divergence): {}, Unattributed mismatches: {}",
        s.total_evals, s.matched_evals, s.excluded_evals, s.unattributed_mismatches
    );
    println!(
        "Matched max rel err: {:.3e}, max abs err: {:.3e}",
        s.max_rel_err_matched, s.max_abs_err_matched
    );
    if !s.exclusions_by_reason.is_empty() {
        println!("Exclusions by reason:");
        for (reason, count) in &s.exclusions_by_reason {
            println!("  {reason}: {count}");
        }
    }
    println!("Mismatches by term (all / unattributed):");
    for name in TERM_NAMES {
        let all = s.term_mismatches_all[name];
        let unattr = s.term_mismatches_unattributed[name];
        println!("  {name:24}: {all:4} / {unattr:4}");
    }
}

#[test]
fn warlord_value_matches_python_on_imported_snapshots() {
    let imported = run_parity_check(false);
    print_summary("imported FixtureState", &imported);
    assert!(imported.total_positions >= 500);
    assert_eq!(
        imported.unattributed_mismatches, 0,
        "unattributed mismatches (imported): {:#?}",
        imported.unattributed_examples
    );

    let recomputed = run_parity_check(true);
    print_summary("canonical Rust longest_road_length", &recomputed);
    assert_eq!(
        recomputed.unattributed_mismatches, 0,
        "unattributed mismatches (recomputed): {:#?}",
        recomputed.unattributed_examples
    );
}
