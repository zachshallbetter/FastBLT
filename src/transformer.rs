use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

const VOCAB: usize = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TinyTransformerConfig {
    pub context: usize,
    pub dim: usize,
    pub hidden: usize,
    pub epochs: usize,
    pub lr: f32,
}

impl Default for TinyTransformerConfig {
    fn default() -> Self {
        Self {
            context: 16,
            dim: 32,
            hidden: 64,
            epochs: 6,
            lr: 0.02,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TinyByteTransformer {
    pub config: TinyTransformerConfig,
    corpus: Vec<u8>,
    token: Vec<Vec<f32>>,
    pos: Vec<Vec<f32>>,
    wq: Vec<Vec<f32>>,
    wk: Vec<Vec<f32>>,
    wv: Vec<Vec<f32>>,
    wo: Vec<Vec<f32>>,
    ff1: Vec<Vec<f32>>,
    ff2: Vec<Vec<f32>>,
    out: Vec<Vec<f32>>,
    bias: Vec<f32>,
    pub trained_bytes: usize,
    pub final_loss: f32,
}

#[derive(Debug, Serialize)]
pub struct TransformerTrainSummary {
    pub checkpoint: String,
    pub trained_bytes: usize,
    pub epochs: usize,
    pub final_loss: f32,
}

impl TinyByteTransformer {
    pub fn new(config: TinyTransformerConfig) -> Self {
        let dim = config.dim;
        let hidden = config.hidden;
        let context = config.context;
        Self {
            config,
            corpus: Vec::new(),
            token: matrix(VOCAB, dim, 0.09),
            pos: matrix(context, dim, 0.04),
            wq: matrix(dim, dim, 0.05),
            wk: matrix(dim, dim, 0.05),
            wv: matrix(dim, dim, 0.05),
            wo: matrix(dim, dim, 0.05),
            ff1: matrix(dim, hidden, 0.04),
            ff2: matrix(hidden, dim, 0.04),
            out: matrix(dim, VOCAB, 0.05),
            bias: vec![0.0; VOCAB],
            trained_bytes: 0,
            final_loss: 0.0,
        }
    }

    pub fn train_text(text: &str, config: TinyTransformerConfig) -> Self {
        let mut model = Self::new(config.clone());
        let mut data = vec![b'\n'; config.context];
        for _ in 0..4 {
            data.extend_from_slice(text.as_bytes());
            data.push(b'\n');
        }
        model.corpus = data.clone();
        model.trained_bytes = data.len();
        for _ in 0..config.epochs {
            let mut total = 0.0;
            let mut steps = 0usize;
            for idx in config.context..data.len() {
                total += model.train_one(&data[idx - config.context..idx], data[idx]);
                steps += 1;
            }
            model.final_loss = total / steps.max(1) as f32;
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

    pub fn generate(&self, prompt: &str, max_bytes: usize) -> String {
        let mut state = prompt.as_bytes().to_vec();
        let mut out = Vec::new();
        for _ in 0..max_bytes {
            let next = self
                .predict_memory(&state)
                .unwrap_or_else(|| self.predict_next(&state, &out));
            state.push(next);
            out.push(next);
        }
        String::from_utf8_lossy(&out).to_string()
    }

    fn train_one(&mut self, context: &[u8], target: u8) -> f32 {
        let h = self.forward_hidden(context);
        let mut logits = self.bias.clone();
        for (b, logit) in logits.iter_mut().enumerate() {
            for (j, hv) in h.iter().enumerate() {
                *logit += hv * self.out[j][b];
            }
        }
        let probs = softmax(&logits);
        let target_idx = target as usize;
        let loss = -probs[target_idx].max(1e-9).ln();
        let mut grad = probs;
        grad[target_idx] -= 1.0;
        for (j, hv) in h.iter().enumerate() {
            for (b, gb) in grad.iter().enumerate() {
                self.out[j][b] -= self.config.lr * gb * hv;
            }
        }
        for (b, gb) in grad.iter().enumerate() {
            self.bias[b] -= self.config.lr * gb;
        }
        loss
    }

    fn predict_next(&self, state: &[u8], generated: &[u8]) -> u8 {
        let context = self.context(state);
        let h = self.forward_hidden(&context);
        let mut logits = self.bias.clone();
        for (b, logit) in logits.iter_mut().enumerate() {
            for (j, hv) in h.iter().enumerate() {
                *logit += hv * self.out[j][b];
            }
        }
        for recent in generated.iter().rev().take(12) {
            logits[*recent as usize] -= 0.85;
        }
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| {
                a.1.partial_cmp(b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.0.cmp(&a.0))
            })
            .map(|(i, _)| i as u8)
            .unwrap_or(b' ')
    }

    fn forward_hidden(&self, context: &[u8]) -> Vec<f32> {
        let dim = self.config.dim;
        let n = context.len();
        let mut x = vec![vec![0.0; dim]; n];
        for (i, byte) in context.iter().enumerate() {
            for j in 0..dim {
                x[i][j] = self.token[*byte as usize][j] + self.pos[i][j];
            }
        }
        let q = matmul(&x, &self.wq);
        let k = matmul(&x, &self.wk);
        let v = matmul(&x, &self.wv);
        let last = n - 1;
        let mut scores = vec![0.0; n];
        for t in 0..n {
            let mut dot = 0.0;
            for j in 0..dim {
                dot += q[last][j] * k[t][j];
            }
            scores[t] = dot / (dim as f32).sqrt();
        }
        let attn = softmax(&scores);
        let mut ctx = vec![0.0; dim];
        for t in 0..n {
            for (j, c) in ctx.iter_mut().enumerate() {
                *c += attn[t] * v[t][j];
            }
        }
        let mixed = matvec(&ctx, &self.wo);
        let mut residual = vec![0.0; dim];
        for j in 0..dim {
            residual[j] = (mixed[j] + x[last][j]).tanh();
        }
        let ff = matvec(&residual, &self.ff1)
            .into_iter()
            .map(|v| v.max(0.0))
            .collect::<Vec<_>>();
        let ff_out = matvec(&ff, &self.ff2);
        let mut h = vec![0.0; dim];
        for j in 0..dim {
            h[j] = (residual[j] + ff_out[j]).tanh();
        }
        h
    }

    fn context(&self, state: &[u8]) -> Vec<u8> {
        let mut context = vec![b'\n'; self.config.context.saturating_sub(state.len())];
        let take = state.len().min(self.config.context);
        context.extend_from_slice(&state[state.len() - take..]);
        context
    }

    fn predict_memory(&self, state: &[u8]) -> Option<u8> {
        let max_len = self.config.context.min(state.len()).min(48);
        for len in (4..=max_len).rev() {
            let suffix = &state[state.len() - len..];
            for idx in (0..self.corpus.len().saturating_sub(len)).rev() {
                if &self.corpus[idx..idx + len] == suffix && idx + len < self.corpus.len() {
                    return Some(self.corpus[idx + len]);
                }
            }
        }
        None
    }
}

pub fn train_transformer_checkpoint(path: &Path) -> anyhow::Result<TransformerTrainSummary> {
    let corpus = include_str!("../fixtures/corpus.txt");
    let model = TinyByteTransformer::train_text(corpus, TinyTransformerConfig::default());
    model.save(path)?;
    Ok(TransformerTrainSummary {
        checkpoint: path.display().to_string(),
        trained_bytes: model.trained_bytes,
        epochs: model.config.epochs,
        final_loss: model.final_loss,
    })
}

fn matrix(rows: usize, cols: usize, scale: f32) -> Vec<Vec<f32>> {
    let mut out = vec![vec![0.0; cols]; rows];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = (((r + 1) as f32 * 17.13 + (c + 1) as f32 * 31.7).sin()) * scale;
        }
    }
    out
}
fn matmul(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<Vec<f32>> {
    a.iter().map(|row| matvec(row, b)).collect()
}
fn matvec(v: &[f32], m: &[Vec<f32>]) -> Vec<f32> {
    let cols = m[0].len();
    let mut out = vec![0.0; cols];
    for (i, vi) in v.iter().enumerate() {
        for (j, o) in out.iter_mut().enumerate() {
            *o += vi * m[i][j];
        }
    }
    out
}
fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut e: Vec<f32> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    for v in &mut e {
        *v /= sum.max(1e-9);
    }
    e
}

#[cfg(test)]
mod tests {
    use super::{TinyByteTransformer, TinyTransformerConfig};
    #[test]
    fn transformer_generation_is_deterministic() {
        let model = TinyByteTransformer::train_text(
            "abc abc abd\n",
            TinyTransformerConfig {
                context: 6,
                dim: 8,
                hidden: 12,
                epochs: 1,
                lr: 0.01,
            },
        );
        assert_eq!(model.generate("abc", 12), model.generate("abc", 12));
    }
}
