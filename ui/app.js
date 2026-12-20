const form = document.querySelector('#generate-form');
const fields = {
  prompt: document.querySelector('#prompt'),
  engine: document.querySelector('#engine'),
  mode: document.querySelector('#mode'),
  maxBytes: document.querySelector('#max-bytes'),
  draftWindow: document.querySelector('#draft-window'),
  output: document.querySelector('#output'),
  baselineOutput: document.querySelector('#baseline-output'),
  matchPill: document.querySelector('#match-pill'),
  bytesGenerated: document.querySelector('#bytes-generated'),
  verifierCalls: document.querySelector('#verifier-calls'),
  verifierByteChecks: document.querySelector('#verifier-byte-checks'),
  draftCalls: document.querySelector('#draft-calls'),
  acceptedBytes: document.querySelector('#accepted-bytes'),
  rejectedBytes: document.querySelector('#rejected-bytes'),
  acceptanceRate: document.querySelector('#acceptance-rate'),
  callReduction: document.querySelector('#call-reduction'),
  effectiveCost: document.querySelector('#effective-cost'),
  costReduction: document.querySelector('#cost-reduction'),
  checkpointStatus: document.querySelector('#checkpoint-status'),
  patches: document.querySelector('#patches'),
};

refreshHealth();

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  fields.output.textContent = 'Generating...';
  fields.baselineOutput.textContent = 'Waiting for verification...';
  fields.matchPill.textContent = 'running';
  fields.matchPill.className = 'pill';

  const isNeural = fields.engine.value === 'neural';
  const isTransformer = fields.engine.value === 'transformer';
  const endpoint = isTransformer ? '/transformer/generate' : (isNeural ? '/neural/generate' : '/generate');
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify((isNeural || isTransformer)
      ? {
          prompt: fields.prompt.value,
          max_bytes: Number(fields.maxBytes.value),
        }
      : {
          prompt: fields.prompt.value,
          mode: fields.mode.value,
          max_bytes: Number(fields.maxBytes.value),
          draft_window: Number(fields.draftWindow.value),
        }),
  });

  if (!response.ok) {
    fields.output.textContent = `Request failed: ${response.status}`;
    fields.baselineOutput.textContent = '';
    fields.matchPill.textContent = 'error';
    fields.matchPill.className = 'pill bad';
    return;
  }

  const result = await response.json();
  if (isNeural || isTransformer) {
    renderNeural(result);
  } else {
    render(result);
  }
});

async function refreshHealth() {
  try {
    const response = await fetch('/health');
    const health = await response.json();
    const transformer = health.transformer_checkpoint_loaded ? `transformer ${health.transformer_dim}d` : 'transformer missing';
    const memory = health.neural_checkpoint_loaded ? `memory ${health.neural_dim}d` : 'memory missing';
    fields.checkpointStatus.textContent = `${transformer} / ${memory}`;
  } catch {
    fields.checkpointStatus.textContent = 'unknown';
  }
}

function render(result) {
  fields.output.textContent = result.output || '(empty output)';
  fields.baselineOutput.textContent = result.baseline_output || result.output || '(empty output)';
  const metrics = result.metrics;
  fields.bytesGenerated.textContent = metrics.bytes_generated;
  fields.verifierCalls.textContent = metrics.verifier_calls;
  fields.verifierByteChecks.textContent = metrics.verifier_byte_checks;
  fields.draftCalls.textContent = metrics.draft_calls;
  fields.acceptedBytes.textContent = metrics.accepted_bytes;
  fields.rejectedBytes.textContent = metrics.rejected_bytes;
  fields.acceptanceRate.textContent = formatPercent(metrics.acceptance_rate);
  fields.callReduction.textContent = formatPercent(metrics.call_reduction_vs_baseline);
  fields.effectiveCost.textContent = metrics.effective_model_cost.toFixed(1);
  fields.costReduction.textContent = formatPercent(metrics.effective_cost_reduction_vs_baseline);

  if (result.matches_baseline === null || result.matches_baseline === undefined) {
    fields.matchPill.textContent = 'baseline';
    fields.matchPill.className = 'pill';
  } else if (result.matches_baseline) {
    fields.matchPill.textContent = 'baseline match';
    fields.matchPill.className = 'pill good';
  } else {
    fields.matchPill.textContent = 'mismatch';
    fields.matchPill.className = 'pill bad';
  }

  fields.patches.replaceChildren(...result.patches.map((patch) => {
    const node = document.createElement('span');
    node.className = 'patch';
    node.title = `bytes ${patch.start}-${patch.end}, len ${patch.len}`;
    node.textContent = patch.text.replaceAll('\n', '↵');
    return node;
  }));
}

function renderNeural(result) {
  fields.output.textContent = result.output || '(empty output)';
  fields.baselineOutput.textContent = `${result.model} does not run baseline equivalence yet.`;
  fields.bytesGenerated.textContent = result.output.length;
  fields.verifierCalls.textContent = '-';
  fields.verifierByteChecks.textContent = '-';
  fields.draftCalls.textContent = '-';
  fields.acceptedBytes.textContent = '-';
  fields.rejectedBytes.textContent = '-';
  fields.acceptanceRate.textContent = '-';
  fields.callReduction.textContent = '-';
  fields.effectiveCost.textContent = '-';
  fields.costReduction.textContent = '-';
  fields.checkpointStatus.textContent = result.checkpoint_loaded ? `loaded ${result.dim}d` : 'missing';
  fields.matchPill.textContent = result.model.includes('transformer') ? 'transformer' : 'memory';
  fields.matchPill.className = 'pill';
  fields.patches.replaceChildren();
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}
