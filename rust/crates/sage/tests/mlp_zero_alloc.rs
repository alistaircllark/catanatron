//! Verifies that `MlpModel::eval_features` and `MlpModel::eval_position` perform zero heap allocations.

use std::alloc::System;

use catanatron_core::PlayerId;
use catanatron_search::{initialize_base, NumberPlacement};
use sage::features::{V1_FEATURE_COUNT, V1_FEATURE_NAMES};
use sage::mlp::MlpModel;
use stats_alloc::{Region, StatsAlloc, INSTRUMENTED_SYSTEM};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

#[test]
fn mlp_eval_performs_zero_heap_allocations() {
    let w1 = vec![vec![0.05_f64; V1_FEATURE_COUNT]; 64];
    let b1 = vec![0.01_f64; 64];
    let w2 = vec![vec![-0.02_f64; 64]; 32];
    let b2 = vec![0.02_f64; 32];
    let w3 = vec![vec![0.1_f64; 32]];
    let b3 = vec![0.0_f64];
    let spec = serde_json::json!({
        "feature_names": V1_FEATURE_NAMES.as_slice(),
        "mean": vec![0.0_f64; V1_FEATURE_COUNT],
        "std": vec![1.0_f64; V1_FEATURE_COUNT],
        "layers": [
            {"W": w1, "b": b1},
            {"W": w2, "b": b2},
            {"W": w3, "b": b3}
        ]
    });

    let model = MlpModel::from_json_str(&spec.to_string()).unwrap();
    let mut scratch = model.make_scratch();
    let (ctx, pos) = initialize_base(4, NumberPlacement::OfficialSpiral, 7, 0).unwrap();
    let p0 = PlayerId::new(0).unwrap();
    let x = [0.25_f64; V1_FEATURE_COUNT];

    // Warm up once outside measured region.
    let _ = model.eval_features(&x, &mut scratch);
    let _ = model.eval_position(&ctx, &pos, p0, &mut scratch);

    let reg = Region::new(GLOBAL);
    let mut acc = 0.0_f64;
    for _ in 0..100 {
        acc += model.eval_features(&x, &mut scratch);
        acc += model.eval_position(&ctx, &pos, p0, &mut scratch);
    }
    let stats = reg.change();
    std::hint::black_box(acc);
    assert_eq!(
        stats.allocations, 0,
        "expected 0 heap allocations during MLP evaluation, got {}",
        stats.allocations
    );
    assert_eq!(stats.reallocations, 0);
}
