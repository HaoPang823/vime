# External Draft overlap diagnostic (CUDA, VIME af03257c)

Use synchronous train.py, non-colocated full NCCL, one rank-local Draft
trainer, offload_train=False, and collect/train/publish intervals 1/1/1.
Set both save intervals to 100 for a short run. Last and checkpoint rounds
retain the serial path. Run at least 5 rounds. Do not reuse the 100000
train/publish intervals from the collector-only ablation.

Set these variables on the driver and in Ray runtime_env.env_vars (strings).
Ensure engine workers inherit them. All switches default to zero.

* VIME_SEND_TIMERS=1 reports serial Target and Draft send RPC wall times on rank zero.
* VIME_DRAFT_OVERLAP=1 runs rank-zero collect (including Ray input resolution
  and head/embedding sync), train and CPU snapshot in a thread on a separate
  CUDA stream while all ranks send Target. No TP operations in this thread.
  The Gloo broadcast joins ranks before the Draft send. No stale proposal.
  No early microbatch streaming. Keep GPU memory headroom for simultaneous
  Draft optimizer and Target export. Abort the job on any publication failure.
* VIME_PROMPT_PREFETCH=1 peeks the next local dataset slice, without consuming
  it. It caches plain prompt encodings only, not requests or sampling state.
  Queue readers, multimodal prompts and epoch wraparound can miss the cache.
* VIME_DRAFT_EVENTS=32 samples every 32nd engine step after instrumentation.
  Before starting Ray, in an isolated writable GPU container on each node run
  python scripts/instrument_draft_gpu.py. This edits the installed vLLM V2
  GPU runner (83c078d95) and keeps a backup. Stop workers and use --undo to
  restore. No V1 runner or Ascend support. Do not install in a shared image.

First compare overlap off/on with events disabled. Then enable prefetch,
then run sampled profiling separately on BOTH baseline and DSpark.
Match hardware, lengths, TP, k, seed, optimizer steps and save cadence.
Use separate output directories. Check published versions, step time, loss,
acceptance and peak memory. Exclude startup and serial saves from overlap stats.

Draft overlap logs use rank-zero wall seconds: target_send, collect, train,
prepare, join_wait (unhidden tail) and draft_send. Stage times overlap with
update_weights_time; do not add them together. Target and Draft send timers
include host RPC waits. Compare to a serial control to detect contention.

VIME_EVENT lines use CUDA stream milliseconds. Group by worker pid, kind,
reqs, tokens, padded and graph mode. Ignore prefill_or_mixed for decode.
target_ms brackets the model execution (including graph dispatch),
gap_ms runs through sampling/postprocess, propose_ms includes drafter setup
and proposal including correction. For baseline ignore propose_ms. Ratios
require comparable contexts and batch sizes. Events do not measure other
streams without dependencies, entire scheduler time or total round cost.
The last outstanding samples may not print. Avoid summing TP rank times.
