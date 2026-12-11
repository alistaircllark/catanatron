//! Verifies that `MlpModel` loads from JSON and matches a numpy float64 forward pass to < 1e-9.

use std::path::PathBuf;

use sage::mlp::MlpModel;
use serde::Deserialize;

#[derive(Deserialize)]
struct ParityFixture {
    model: serde_json::Value,
    inputs: Vec<Vec<f64>>,
    expected_outputs: Vec<f64>,
}

#[test]
fn mlp_json_matches_numpy_forward_pass_to_1e_9() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("mlp_numpy_parity.json");
    let text = std::fs::read_to_string(&fixture_path).expect("read parity fixture");
    let fixture: ParityFixture = serde_json::from_str(&text).expect("parse parity fixture");

    let model = MlpModel::from_json_str(&fixture.model.to_string()).expect("load MLP JSON");
    let mut scratch = model.make_scratch();

    assert_eq!(fixture.inputs.len(), fixture.expected_outputs.len());
    assert!(!fixture.inputs.is_empty());

    let mut max_abs_err = 0.0_f64;
    for (idx, (x, &expected)) in fixture
        .inputs
        .iter()
        .zip(fixture.expected_outputs.iter())
        .enumerate()
    {
        let got = model.eval_features(x, &mut scratch);
        let err = (got - expected).abs();
        max_abs_err = max_abs_err.max(err);
        assert!(
            err < 1e-9,
            "case {idx}: Rust={got}, numpy={expected}, abs_err={err}"
        );
    }
    assert!(max_abs_err < 1e-12, "max_abs_err={max_abs_err}");
}
