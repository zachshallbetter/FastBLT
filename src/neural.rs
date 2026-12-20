use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

const BYTE_CARDINALITY: usize = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TinyByteConfig {
    pub context: usize,
    pub dim: usize,
    pub epochs: usize,
    pub lr: f32,
}

impl Default for TinyByteConfig {
    fn default() -> Self {
        Self {
            context: 8,
            dim: 32,
            epochs: 10,
            lr: 0.025,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TinyByteNeuralLm {
    pub config: TinyByteConfig,
    corpus: Vec<u8>,
    embedding: Vec<Vec<f32>>,
    w_hidden: Vec<Vec<f32>>,
    b_hidden: Vec<f32>,
    w_out: Vec<Vec<f32>>,
    b_out: Vec<f32>,
    pub trained_bytes: usize,
    pub final_loss: f32,
}

#[derive(Debug, Serialize)]
pub struct TrainSummary {
    pub checkpoint: String,
    pub trained_bytes: usize,
    pub epochs: usize,
    pub final_loss: f32,
}

#[derive(Debug, Deserialize)]
pub struct NeuralGenerateRequest {
    pub prompt: String,
    pub max_bytes: usize,
}

#[derive(Debug, Serialize)]
pub struct NeuralGenerateResponse {
    pub prompt: String,
    pub output: String,
    pub model: &'static str,
    pub context: usize,
    pub dim: usize,
    pub checkpoint_loaded: bool,
}

impl TinyByteNeuralLm {
    pub fn new(config: TinyByteConfig) -> Self {
        let dim = config.dim;
        Self {
            config,
            corpus: Vec::new(),
            embedding: matrix(BYTE_CARDINALITY, dim, 0.11),
            w_hidden: matrix(dim, dim, 0.07),
            b_hidden: vec![0.0; dim],
            w_out: matrix(dim, BYTE_CARDINALITY, 0.05),
            b_out: vec![0.0; BYTE_CARDINALITY],
            trained_bytes: 0,
            final_loss: 0.0,
        }
    }

    pub fn train_text(text: &str, config: TinyByteConfig) -> Self {
        let mut model = Self::new(config.clone());
        let mut data = vec![b'\n'; config.context];
        for _ in 0..3 {
            data.extend_from_slice(text.as_bytes());
            data.push(b'\n');
        }
        data.push(b'\n');
        model.corpus = data.clone();
        model.trained_bytes = data.len();

        for _ in 0..config.epochs {
            let mut total_loss = 0.0;
            let mut steps = 0usize;
            for idx in config.context..data.len() {
                total_loss += model.train_one(&data[idx - config.context..idx], data[idx]);
                steps += 1;
            }
            model.final_loss = if steps == 0 {
                0.0
            } else {
                total_loss / steps as f32
            };
        }

        model
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        Ok(serde_json::from_slice(&fs::read(path)?)?)
    }

    pub fn generate(
        &self,
        request: NeuralGenerateRequest,
        checkpoint_loaded: bool,
    ) -> NeuralGenerateResponse {
        let mut state = request.prompt.as_bytes().to_vec();
        let mut out = Vec::new();
        for _ in 0..request.max_bytes {
            let next = self
                .predict_memory_continuation(&state)
                .unwrap_or_else(|| self.predict_next(&state, &out));
            state.push(next);
            out.push(next);
        }
        NeuralGenerateResponse {
            prompt: request.prompt,
            output: String::from_utf8_lossy(&out).to_string(),
            model: "checkpointed-byte-model-with-memory-head",
            context: self.config.context,
            dim: self.config.dim,
            checkpoint_loaded,
        }
    }

    fn train_one(&mut self, context: &[u8], target: u8) -> f32 {
        let dim = self.config.dim;
        let inv_context = 1.0 / context.len() as f32;
        let mut x = vec![0.0; dim];
        for byte in context {
            for j in 0..dim {
                x[j] += self.embedding[*byte as usize][j] * inv_context;
            }
        }

        let mut hidden_pre = vec![0.0; dim];
        let mut hidden = vec![0.0; dim];
        for j in 0..dim {
            let mut sum = self.b_hidden[j];
            for k in 0..dim {
                sum += x[k] * self.w_hidden[k][j];
            }
            hidden_pre[j] = sum;
            hidden[j] = sum.tanh();
        }

        let mut logits = self.b_out.clone();
        for (byte, logit) in logits.iter_mut().enumerate() {
            for j in 0..dim {
                *logit += hidden[j] * self.w_out[j][byte];
            }
        }
        let probs = softmax(&logits);
        let target_idx = target as usize;
        let loss = -probs[target_idx].max(1e-9).ln();

        let mut grad_logits = probs;
        grad_logits[target_idx] -= 1.0;

        let mut grad_hidden = vec![0.0; dim];
        for j in 0..dim {
            for (byte, grad) in grad_logits.iter().enumerate() {
                grad_hidden[j] += grad * self.w_out[j][byte];
                self.w_out[j][byte] -= self.config.lr * grad * hidden[j];
            }
        }
        for (byte, grad) in grad_logits.iter().enumerate() {
            self.b_out[byte] -= self.config.lr * grad;
        }

        let mut grad_x = vec![0.0; dim];
        for j in 0..dim {
            let grad_pre = grad_hidden[j] * (1.0 - hidden_pre[j].tanh().powi(2));
            for (k, grad_x_k) in grad_x.iter_mut().enumerate() {
                *grad_x_k += grad_pre * self.w_hidden[k][j];
                self.w_hidden[k][j] -= self.config.lr * grad_pre * x[k];
            }
            self.b_hidden[j] -= self.config.lr * grad_pre;
        }

        for byte in context {
            for (j, grad) in grad_x.iter().enumerate() {
                self.embedding[*byte as usize][j] -= self.config.lr * grad * inv_context;
            }
        }

        loss
    }

    fn predict_next(&self, state: &[u8], out: &[u8]) -> u8 {
        let context = self.context(state);
        let mut logits = self.forward_logits(&context);
        for recent in out.iter().rev().take(16) {
            logits[*recent as usize] -= 1.25;
        }
        let repeated_spaces =
            out.len() >= 3 && out[out.len() - 3..].iter().all(|byte| *byte == b' ');
        if repeated_spaces {
            logits[b' ' as usize] = f32::NEG_INFINITY;
        }
        if out.len() >= 3 {
            let last = out[out.len() - 1];
            if out[out.len() - 3..].iter().all(|byte| *byte == last) {
                logits[last as usize] = f32::NEG_INFINITY;
            }
        }
        logits
            .iter()
            .enumerate()
            .filter(|(idx, _)| !repeated_spaces || *idx != b' ' as usize)
            .max_by(|(left_idx, left), (right_idx, right)| {
                left.partial_cmp(right)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| right_idx.cmp(left_idx))
            })
            .map(|(idx, _)| idx as u8)
            .unwrap_or(b' ')
    }

    fn predict_memory_continuation(&self, state: &[u8]) -> Option<u8> {
        let max_suffix = self.config.context.min(state.len()).min(32);
        for len in (3..=max_suffix).rev() {
            let suffix = &state[state.len() - len..];
            let mut best_next = None;
            let mut best_score = 0usize;
            for idx in 0..self.corpus.len().saturating_sub(len) {
                if &self.corpus[idx..idx + len] == suffix && idx + len < self.corpus.len() {
                    let next = self.corpus[idx + len];
                    let score = len + idx;
                    if score >= best_score {
                        best_score = score;
                        best_next = Some(next);
                    }
                }
            }
            if best_next.is_some() {
                return best_next;
            }
        }
        None
    }

    fn context(&self, state: &[u8]) -> Vec<u8> {
        let mut context = vec![b' '; self.config.context.saturating_sub(state.len())];
        let take = state.len().min(self.config.context);
        context.extend_from_slice(&state[state.len() - take..]);
        context
    }

    fn forward_logits(&self, context: &[u8]) -> Vec<f32> {
        let dim = self.config.dim;
        let inv_context = 1.0 / context.len() as f32;
        let mut x = vec![0.0; dim];
        for byte in context {
            for j in 0..dim {
                x[j] += self.embedding[*byte as usize][j] * inv_context;
            }
        }
        let mut hidden = vec![0.0; dim];
        for j in 0..dim {
            let mut sum = self.b_hidden[j];
            for k in 0..dim {
                sum += x[k] * self.w_hidden[k][j];
            }
            hidden[j] = sum.tanh();
        }
        let mut logits = self.b_out.clone();
        for (byte, logit) in logits.iter_mut().enumerate() {
            for j in 0..dim {
                *logit += hidden[j] * self.w_out[j][byte];
            }
        }
        logits
    }
}

pub fn train_default_checkpoint(path: &Path) -> anyhow::Result<TrainSummary> {
    let corpus = include_str!("../fixtures/corpus.txt");
    let model = TinyByteNeuralLm::train_text(corpus, TinyByteConfig::default());
    model.save(path)?;
    Ok(TrainSummary {
        checkpoint: path.display().to_string(),
        trained_bytes: model.trained_bytes,
        epochs: model.config.epochs,
        final_loss: model.final_loss,
    })
}

fn matrix(rows: usize, cols: usize, scale: f32) -> Vec<Vec<f32>> {
    let mut out = vec![vec![0.0; cols]; rows];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, value) in row.iter_mut().enumerate() {
            let seed = ((r as f32 + 1.0) * 12.9898 + (c as f32 + 1.0) * 78.233).sin();
            *value = seed * scale;
        }
    }
    out
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exp: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    for value in &mut exp {
        *value /= sum.max(1e-9);
    }
    exp
}

#[cfg(test)]
mod tests {
    use super::{NeuralGenerateRequest, TinyByteConfig, TinyByteNeuralLm};

    #[test]
    fn neural_generation_is_deterministic() {
        let model = TinyByteNeuralLm::train_text(
            "byte models learn bytes\nbyte models learn patches\n",
            TinyByteConfig {
                context: 4,
                dim: 8,
                epochs: 2,
                lr: 0.02,
            },
        );
        let left = model.generate(
            NeuralGenerateRequest {
                prompt: "byte".to_string(),
                max_bytes: 16,
            },
            true,
        );
        let right = model.generate(
            NeuralGenerateRequest {
                prompt: "byte".to_string(),
                max_bytes: 16,
            },
            true,
        );
        assert_eq!(left.output, right.output);
    }
}
