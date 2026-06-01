# Phase B — Predictive Inference and Link-Based Learning

## Current Finding

Checkpoint `astl_pc_sse_v25/best` shows stable spikes and useful TCD/SSE credit,
but generation tests show that PC is still mostly a light controller. It changes
threshold bias and residual scale, yet it does not reliably improve prompt
adherence or remove output attractors without help from the output guard.

The project rule for this phase is:

> Durable improvement must pass through neuron activity, prediction error,
> TCD eligibility, and SSE credit. Output filters are diagnostics/safety tools,
> not the primary learning mechanism.

## Near-Term Direction

- Keep PC control caps conservative. Do not make text look better by only
  forcing logits or globally damping spikes.
- Increase PC influence first through component-local TCD/SSE credit:
  prediction error should reinforce or weaken recently eligible neuron links.
- Add predictive inference settle probes during generation. These probes may
  update short-lived PC state/control, but must not advance recurrent time or
  mutate weights/TCD edges unless explicitly running an online-learning test.
- Treat `output_guard` as a measurement and safety layer. If generation improves
  only when guard penalties are active and TCD/SSE edge deltas remain near zero,
  the change is considered output patching, not learned reasoning.

## Online Learning Note

Future online learning should not update the full TCD graph in the hot path for
every generated token. On Apple Silicon unified memory, CPU-side graph updates
are viable, but they must be batched or committed asynchronously:

- generation reads cached TCD bias/scale/hints;
- token events accumulate in a small buffer;
- TCD/SSE commits happen every chunk or during idle windows;
- control caches are rebuilt after commit.

This keeps the long-term goal intact: the model learns through sparse neuron
links without making generation latency dominated by CPU graph mutation.

## Acceptance Criteria for Next Probe

- PC settle reduces prediction error or loop pressure before strong guard
  penalties are applied.
- TCD/SSE logs show nonzero eligibility, component credit edges, and edge deltas.
- Generation quality improves relative to v25 under the same prompts and
  decoding settings.
- If only guard-enabled output improves, continue improving PC/SSE rather than
  training longer.
