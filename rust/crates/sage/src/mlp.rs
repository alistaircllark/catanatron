//! Dense ReLU MLP inference loaded from JSON with zero allocations per call.

use std::fs;
use std::path::Path;

use catanatron_core::{GameContext, PlayerId, Position};
use catanatron_search::{winning_player, WIN_VALUE};
use serde::Deserialize;

use crate::features::{
    extract_sage_features, SAGE_FEATURE_COUNT, SAGE_FEATURE_NAMES, V1_FEATURE_COUNT,
    V1_FEATURE_NAMES,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MlpFeatureKind {
    V1,
    Sage,
}

impl MlpFeatureKind {
    pub const fn len(self) -> usize {
        match self {
            Self::V1 => V1_FEATURE_COUNT,
            Self::Sage => SAGE_FEATURE_COUNT,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DenseLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `out_dim * in_dim` weight matrix.
    pub weights: Vec<f64>,
    pub bias: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct MlpModel {
    pub feature_kind: MlpFeatureKind,
    pub feature_names: Vec<String>,
    pub mean: Vec<f64>,
    pub inv_std: Vec<f64>,
    pub layers: Vec<DenseLayer>,
    pub max_width: usize,
}

/// Reusable scratch buffers so `eval_features` / `eval_position` perform zero heap allocations.
#[derive(Clone, Debug)]
pub struct MlpScratch {
    features: [f64; SAGE_FEATURE_COUNT],
    buf_a: Vec<f64>,
    buf_b: Vec<f64>,
}

#[derive(Deserialize)]
struct RawMlpJson {
    feature_names: Vec<String>,
    mean: Vec<f64>,
    std: Vec<f64>,
    layers: Vec<RawLayerJson>,
}

#[derive(Deserialize)]
struct RawLayerJson {
    #[serde(rename = "W")]
    w: Vec<Vec<f64>>,
    b: Vec<f64>,
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut a_chunks = a.chunks_exact(4);
    let mut b_chunks = b.chunks_exact(4);
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for (ac, bc) in (&mut a_chunks).zip(&mut b_chunks) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        sum += x * y;
    }
    sum
}

impl MlpModel {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read MLP JSON {}: {e}", path.display()))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let raw: RawMlpJson =
            serde_json::from_str(text).map_err(|e| format!("invalid MLP JSON: {e}"))?;

        let feature_kind = if raw.feature_names.len() == V1_FEATURE_COUNT
            && raw
                .feature_names
                .iter()
                .zip(V1_FEATURE_NAMES.iter())
                .all(|(a, b)| a == b)
        {
            MlpFeatureKind::V1
        } else if raw.feature_names.len() == SAGE_FEATURE_COUNT
            && raw
                .feature_names
                .iter()
                .zip(SAGE_FEATURE_NAMES.iter())
                .all(|(a, b)| a == b)
        {
            MlpFeatureKind::Sage
        } else {
            return Err(format!(
                "MLP feature_names mismatch (got {} features; expected exact V1 ({}) or Sage ({}) list)",
                raw.feature_names.len(),
                V1_FEATURE_COUNT,
                SAGE_FEATURE_COUNT,
            ));
        };

        let in_dim = feature_kind.len();
        if raw.mean.len() != in_dim || raw.std.len() != in_dim {
            return Err(format!(
                "mean/std length mismatch: mean={}, std={}, expected={in_dim}",
                raw.mean.len(),
                raw.std.len()
            ));
        }

        let mut inv_std = Vec::with_capacity(in_dim);
        for (i, (&m, &s)) in raw.mean.iter().zip(raw.std.iter()).enumerate() {
            if !m.is_finite() || !s.is_finite() || s <= 0.0 {
                return Err(format!("invalid mean/std at index {i}: mean={m}, std={s}"));
            }
            inv_std.push(1.0 / s);
        }

        if raw.layers.is_empty() {
            return Err("MLP must have at least one layer".to_string());
        }

        let mut prev_dim = in_dim;
        let mut max_width = in_dim;
        let mut layers = Vec::with_capacity(raw.layers.len());

        for (layer_idx, layer) in raw.layers.into_iter().enumerate() {
            let out_dim = layer.w.len();
            if out_dim == 0 {
                return Err(format!("layer {layer_idx} has 0 output rows"));
            }
            if layer.b.len() != out_dim {
                return Err(format!(
                    "layer {layer_idx} bias len {} != weight rows {out_dim}",
                    layer.b.len()
                ));
            }
            let mut weights = Vec::with_capacity(out_dim * prev_dim);
            for (row_idx, row) in layer.w.into_iter().enumerate() {
                if row.len() != prev_dim {
                    return Err(format!(
                        "layer {layer_idx} row {row_idx} len {} != expected in_dim {prev_dim}",
                        row.len()
                    ));
                }
                if !row.iter().all(|v| v.is_finite()) {
                    return Err(format!("non-finite weight in layer {layer_idx} row {row_idx}"));
                }
                weights.extend_from_slice(&row);
            }
            if !layer.b.iter().all(|v| v.is_finite()) {
                return Err(format!("non-finite bias in layer {layer_idx}"));
            }
            max_width = max_width.max(out_dim);
            layers.push(DenseLayer {
                in_dim: prev_dim,
                out_dim,
                weights,
                bias: layer.b,
            });
            prev_dim = out_dim;
        }

        if prev_dim != 1 {
            return Err(format!(
                "MLP output dimension must be 1, got {prev_dim}"
            ));
        }

        Ok(Self {
            feature_kind,
            feature_names: raw.feature_names,
            mean: raw.mean,
            inv_std,
            layers,
            max_width,
        })
    }

    pub fn make_scratch(&self) -> MlpScratch {
        MlpScratch {
            features: [0.0; SAGE_FEATURE_COUNT],
            buf_a: vec![0.0; self.max_width],
            buf_b: vec![0.0; self.max_width],
        }
    }

    /// Evaluates the MLP logit on `raw_features` (length must match `feature_kind.len()`),
    /// performing zero heap allocations.
    #[inline]
    pub fn eval_features(&self, raw_features: &[f64], scratch: &mut MlpScratch) -> f64 {
        let in_dim = self.feature_kind.len();
        debug_assert_eq!(raw_features.len(), in_dim);

        for i in 0..in_dim {
            scratch.buf_a[i] = (raw_features[i] - self.mean[i]) * self.inv_std[i];
        }

        let last_idx = self.layers.len() - 1;
        let mut cur_in_a = true;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let apply_relu = layer_idx != last_idx;
            let (src, dst) = if cur_in_a {
                (&scratch.buf_a[..layer.in_dim], &mut scratch.buf_b[..layer.out_dim])
            } else {
                (&scratch.buf_b[..layer.in_dim], &mut scratch.buf_a[..layer.out_dim])
            };

            for (row_idx, out_slot) in dst.iter_mut().enumerate() {
                let row_offset = row_idx * layer.in_dim;
                let row = &layer.weights[row_offset..row_offset + layer.in_dim];
                let acc = layer.bias[row_idx] + dot_f64(row, src);
                *out_slot = if apply_relu && acc < 0.0 { 0.0 } else { acc };
            }
            cur_in_a = !cur_in_a;
        }

        if cur_in_a {
            scratch.buf_a[0]
        } else {
            scratch.buf_b[0]
        }
    }

    /// Evaluates a `(context, position, player)` leaf using the MLP, with `±WIN_VALUE` for
    /// terminal states (matching `WarlordNetPlayer` / `LearnedValue.__call__`), performing
    /// zero heap allocations.
    #[inline]
    pub fn eval_position(
        &self,
        context: &GameContext,
        position: &Position,
        player: PlayerId,
        scratch: &mut MlpScratch,
    ) -> f64 {
        if let Some(winner) = winning_player(position) {
            return if winner == player {
                WIN_VALUE
            } else {
                -WIN_VALUE
            };
        }
        extract_sage_features(context, position, player, &mut scratch.features);
        let in_dim = self.feature_kind.len();
        // Copy normalized inputs directly from scratch.features into buf_a without borrowing both.
        for i in 0..in_dim {
            scratch.buf_a[i] = (scratch.features[i] - self.mean[i]) * self.inv_std[i];
        }
        let last_idx = self.layers.len() - 1;
        let mut cur_in_a = true;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let apply_relu = layer_idx != last_idx;
            let (src, dst) = if cur_in_a {
                (&scratch.buf_a[..layer.in_dim], &mut scratch.buf_b[..layer.out_dim])
            } else {
                (&scratch.buf_b[..layer.in_dim], &mut scratch.buf_a[..layer.out_dim])
            };
            for (row_idx, out_slot) in dst.iter_mut().enumerate() {
                let row_offset = row_idx * layer.in_dim;
                let row = &layer.weights[row_offset..row_offset + layer.in_dim];
                let acc = layer.bias[row_idx] + dot_f64(row, src);
                *out_slot = if apply_relu && acc < 0.0 { 0.0 } else { acc };
            }
            cur_in_a = !cur_in_a;
        }
        if cur_in_a {
            scratch.buf_a[0]
        } else {
            scratch.buf_b[0]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use catanatron_search::{initialize_base, NumberPlacement};

    #[test]
    fn rejects_mismatched_feature_names() {
        let bad = serde_json::json!({
            "feature_names": ["wrong_a", "wrong_b"],
            "mean": [0.0, 0.0],
            "std": [1.0, 1.0],
            "layers": [{"W": [[1.0, 2.0]], "b": [0.0]}]
        });
        let err = MlpModel::from_json_str(&bad.to_string()).unwrap_err();
        assert!(err.contains("feature_names mismatch"), "{err}");
    }

    #[test]
    fn forward_pass_matches_manual_calculation() {
        let mut w1 = vec![vec![0.0_f64; V1_FEATURE_COUNT]; 2];
        w1[0][0] = 0.5;
        w1[0][1] = -0.25;
        w1[1][0] = -1.0;
        w1[1][2] = 0.75;
        let b1 = vec![0.1, -0.5];
        let w2 = vec![vec![2.0, -3.0]];
        let b2 = vec![0.25];
        let mean = vec![1.0; V1_FEATURE_COUNT];
        let std = vec![2.0; V1_FEATURE_COUNT];

        let json = serde_json::json!({
            "feature_names": V1_FEATURE_NAMES.as_slice(),
            "mean": mean,
            "std": std,
            "layers": [
                {"W": w1, "b": b1},
                {"W": w2, "b": b2}
            ]
        });
        let model = MlpModel::from_json_str(&json.to_string()).unwrap();
        let mut scratch = model.make_scratch();

        let mut x = [1.0_f64; V1_FEATURE_COUNT];
        x[0] = 3.0; // norm = (3-1)/2 = 1.0
        x[1] = 5.0; // norm = (5-1)/2 = 2.0
        x[2] = 9.0; // norm = (9-1)/2 = 4.0
        // h0 = max(0, 0.5*1.0 - 0.25*2.0 + 0.1) = max(0, 0.1) = 0.1
        // h1 = max(0, -1.0*1.0 + 0.75*4.0 - 0.5) = max(0, 1.5) = 1.5
        // out = 2.0*0.1 - 3.0*1.5 + 0.25 = 0.2 - 4.5 + 0.25 = -4.05
        let y = model.eval_features(&x, &mut scratch);
        assert!((y - (-4.05)).abs() < 1e-12, "got {y}");

        // Also test eval_position executes cleanly.
        let (ctx, pos) = initialize_base(4, NumberPlacement::OfficialSpiral, 7, 0).unwrap();
        let p0 = PlayerId::new(0).unwrap();
        let val = model.eval_position(&ctx, &pos, p0, &mut scratch);
        assert!(val.is_finite());
    }
}
