use crate::patcher::{BytePatch, patch_bytes};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

const DEFAULT_CORPUS: &str = include_str!("../fixtures/corpus.txt");
const END_BYTE: u8 = 0;
const FALLBACK_BYTE: u8 = b' ';

#[derive(Clone, Copy, Debug, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum DecodeMode {
    Baseline,
    Speculative,
}

#[derive(Debug, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub mode: DecodeMode,
    pub max_bytes: usize,
    pub draft_window: usize,
}

#[derive(Debug, Serialize)]
pub struct GenerateResponse {
    pub prompt: String,
    pub output: String,
    pub mode: DecodeMode,
    pub metrics: DecodeMetrics,
    pub patches: Vec<BytePatch>,
    pub baseline_output: Option<String>,
    pub matches_baseline: Option<bool>,
}

#[derive(Debug, Default, Serialize)]
pub struct DecodeMetrics {
    pub bytes_generated: usize,
    pub verifier_calls: usize,
    pub verifier_byte_checks: usize,
    pub draft_calls: usize,
    pub drafted_bytes: usize,
    pub accepted_bytes: usize,
    pub rejected_bytes: usize,
    pub acceptance_rate: f64,
    pub call_reduction_vs_baseline: f64,
    pub effective_model_cost: f64,
    pub effective_cost_reduction_vs_baseline: f64,
    pub elapsed_ms: u128,
    pub bytes_per_second: f64,
}

#[derive(Debug, Clone)]
pub struct ToyByteLm {
    order: usize,
    draft_order: usize,
    full_counts: BTreeMap<Vec<u8>, BTreeMap<u8, usize>>,
    draft_counts: BTreeMap<Vec<u8>, BTreeMap<u8, usize>>,
}

impl ToyByteLm {
    pub fn default_trained() -> Self {
        Self::train(DEFAULT_CORPUS.as_bytes(), 4)
    }

    pub fn train(corpus: &[u8], order: usize) -> Self {
        assert!(order > 0, "order must be positive");
        let draft_order = order.saturating_sub(1).max(1);
        let mut full_counts: BTreeMap<Vec<u8>, BTreeMap<u8, usize>> = BTreeMap::new();
        let mut draft_counts: BTreeMap<Vec<u8>, BTreeMap<u8, usize>> = BTreeMap::new();
        let mut padded = vec![b' '; order];
        padded.extend_from_slice(corpus);
        padded.push(END_BYTE);

        for idx in order..padded.len() {
            let next = padded[idx];
            let context = padded[idx - order..idx].to_vec();
            *full_counts
                .entry(context)
                .or_default()
                .entry(next)
                .or_default() += 1;
            *draft_counts
                .entry(padded[idx - draft_order..idx].to_vec())
                .or_default()
                .entry(next)
                .or_default() += 1;
        }

        Self {
            order,
            draft_order,
            full_counts,
            draft_counts,
        }
    }

    pub fn generate(&self, request: GenerateRequest) -> GenerateResponse {
        let started = Instant::now();
        let (output_bytes, mut metrics) = match request.mode {
            DecodeMode::Baseline => {
                self.generate_baseline(request.prompt.as_bytes(), request.max_bytes)
            }
            DecodeMode::Speculative => self.generate_speculative(
                request.prompt.as_bytes(),
                request.max_bytes,
                request.draft_window.max(1),
            ),
        };
        metrics.elapsed_ms = started.elapsed().as_millis();
        metrics.bytes_per_second = if metrics.elapsed_ms == 0 {
            metrics.bytes_generated as f64
        } else {
            metrics.bytes_generated as f64 / (metrics.elapsed_ms as f64 / 1000.0)
        };

        let output = String::from_utf8_lossy(&output_bytes).to_string();
        let patches = patch_bytes(output.as_bytes(), 12);
        let (baseline_output, matches_baseline) = if matches!(request.mode, DecodeMode::Speculative)
        {
            let (baseline_bytes, _) =
                self.generate_baseline(request.prompt.as_bytes(), request.max_bytes);
            let baseline = String::from_utf8_lossy(&baseline_bytes).to_string();
            let matches = baseline == output;
            (Some(baseline), Some(matches))
        } else {
            (None, None)
        };

        GenerateResponse {
            prompt: request.prompt,
            output,
            mode: request.mode,
            metrics,
            patches,
            baseline_output,
            matches_baseline,
        }
    }

    fn generate_baseline(&self, prompt: &[u8], max_bytes: usize) -> (Vec<u8>, DecodeMetrics) {
        let mut state = prompt.to_vec();
        let mut out = Vec::new();
        let mut metrics = DecodeMetrics::default();

        for _ in 0..max_bytes {
            metrics.verifier_calls += 1;
            metrics.verifier_byte_checks += 1;
            let next = self.predict_full(&state);
            if next == END_BYTE {
                break;
            }
            state.push(next);
            out.push(next);
        }

        metrics.bytes_generated = out.len();
        metrics.effective_model_cost = metrics.verifier_calls as f64;
        (out, metrics)
    }

    fn generate_speculative(
        &self,
        prompt: &[u8],
        max_bytes: usize,
        draft_window: usize,
    ) -> (Vec<u8>, DecodeMetrics) {
        let mut state = prompt.to_vec();
        let mut out = Vec::new();
        let mut metrics = DecodeMetrics::default();

        while out.len() < max_bytes {
            let remaining = max_bytes - out.len();
            let draft_len = draft_window.min(remaining);
            let draft = self.draft_bytes(&state, draft_len);
            metrics.draft_calls += 1;
            metrics.drafted_bytes += draft.len();
            metrics.verifier_calls += 1;

            if draft.is_empty() {
                let verified = self.predict_full(&state);
                metrics.verifier_byte_checks += 1;
                if verified == END_BYTE {
                    break;
                }
                state.push(verified);
                out.push(verified);
                continue;
            }

            let mut accepted_all = true;
            for candidate in draft {
                metrics.verifier_byte_checks += 1;
                let verified = self.predict_full(&state);
                if verified == END_BYTE {
                    accepted_all = false;
                    break;
                }

                if candidate == verified {
                    metrics.accepted_bytes += 1;
                    state.push(candidate);
                    out.push(candidate);
                } else {
                    metrics.rejected_bytes += 1;
                    state.push(verified);
                    out.push(verified);
                    accepted_all = false;
                    break;
                }

                if out.len() >= max_bytes {
                    break;
                }
            }

            if accepted_all && out.len() < max_bytes {
                continue;
            }
        }

        metrics.bytes_generated = out.len();
        metrics.acceptance_rate = if metrics.drafted_bytes == 0 {
            0.0
        } else {
            metrics.accepted_bytes as f64 / metrics.drafted_bytes as f64
        };
        metrics.call_reduction_vs_baseline = if max_bytes == 0 {
            0.0
        } else {
            1.0 - metrics.verifier_calls as f64 / max_bytes as f64
        };
        metrics.effective_model_cost =
            metrics.verifier_calls as f64 + metrics.draft_calls as f64 * 0.15;
        metrics.effective_cost_reduction_vs_baseline = if max_bytes == 0 {
            0.0
        } else {
            1.0 - metrics.effective_model_cost / max_bytes as f64
        };
        (out, metrics)
    }

    fn draft_bytes(&self, state: &[u8], len: usize) -> Vec<u8> {
        let mut draft_state = state.to_vec();
        let mut draft = Vec::with_capacity(len);
        for _ in 0..len {
            let next = self.predict_draft(&draft_state);
            if next == END_BYTE {
                break;
            }
            draft_state.push(next);
            draft.push(next);
        }
        draft
    }

    fn predict_full(&self, state: &[u8]) -> u8 {
        let context = self.context(state);
        self.full_counts
            .get(&context)
            .and_then(most_frequent_byte)
            .unwrap_or(FALLBACK_BYTE)
    }

    fn predict_draft(&self, state: &[u8]) -> u8 {
        let context = self.context_with_order(state, self.draft_order);
        self.draft_counts
            .get(&context)
            .and_then(most_frequent_byte)
            .unwrap_or(FALLBACK_BYTE)
    }

    fn context(&self, state: &[u8]) -> Vec<u8> {
        self.context_with_order(state, self.order)
    }

    fn context_with_order(&self, state: &[u8], order: usize) -> Vec<u8> {
        let mut context = vec![b' '; order.saturating_sub(state.len())];
        let take = state.len().min(order);
        context.extend_from_slice(&state[state.len() - take..]);
        context
    }
}

fn most_frequent_byte(counts: &BTreeMap<u8, usize>) -> Option<u8> {
    counts
        .iter()
        .max_by(|(left_byte, left_count), (right_byte, right_count)| {
            left_count
                .cmp(right_count)
                .then_with(|| right_byte.cmp(left_byte))
        })
        .map(|(byte, _)| *byte)
}

#[cfg(test)]
mod tests {
    use super::{DecodeMode, GenerateRequest, ToyByteLm};

    #[test]
    fn speculative_matches_baseline() {
        let model = ToyByteLm::default_trained();
        let response = model.generate(GenerateRequest {
            prompt: "The byte latent transformer".to_string(),
            mode: DecodeMode::Speculative,
            max_bytes: 96,
            draft_window: 5,
        });
        assert_eq!(response.matches_baseline, Some(true));
    }

    #[test]
    fn generation_is_deterministic() {
        let model = ToyByteLm::default_trained();
        let left = model.generate(GenerateRequest {
            prompt: "Rust".to_string(),
            mode: DecodeMode::Baseline,
            max_bytes: 64,
            draft_window: 4,
        });
        let right = model.generate(GenerateRequest {
            prompt: "Rust".to_string(),
            mode: DecodeMode::Baseline,
            max_bytes: 64,
            draft_window: 4,
        });
        assert_eq!(left.output, right.output);
    }
}
