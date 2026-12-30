"""Install sampled CUDA event probes in the pinned V2 runner before Ray starts."""
import argparse
import importlib.util
import os
import shutil
from pathlib import Path

HELPER = '''

# VIME_DRAFT_EVENTS_BEGIN
import os as _probe_os
from collections import deque as _deque


class _DraftEvents:
    def __init__(self):
        self.pending = _deque()
        self.every = int(_probe_os.getenv("VIME_DRAFT_EVENTS", "0"))
        self.step = 0
        self.current = None
        if self.every:
            print(f"VIME_EVENT enabled every={self.every} pid={_probe_os.getpid()}", flush=True)

    def start(self, state, batch, mode, dummy):
        self.current = None
        if not self.every or dummy or state is None or torch.cuda.is_current_stream_capturing():
            return
        while self.pending and self.pending[0][1][-1].query():
            meta, events = self.pending.popleft()
            t0, t1, t2, t3 = events
            print(f"VIME_EVENT {meta} target_ms={t0.elapsed_time(t1):.4f} "
                  f"gap_ms={t1.elapsed_time(t2):.4f} propose_ms={t2.elapsed_time(t3):.4f}", flush=True)
        self.step += 1
        if self.step % self.every or len(self.pending) >= 64:
            return
        drafts = state.num_draft_tokens_np
        n = int(drafts.sum()) if drafts is not None else 0
        kind = "prefill_or_mixed" if state.has_prefill else ("verify" if n else "decode")
        meta = (f"pid={_probe_os.getpid()} step={self.step} kind={kind} "
                f"reqs={batch.num_reqs} tokens={batch.num_tokens} "
                f"padded={batch.num_tokens_after_padding} drafts={n} mode={mode}")
        self.current = (meta, [torch.cuda.Event(enable_timing=True) for _ in range(4)])
        self.mark(0)

    def mark(self, idx):
        if self.current is None:
            return
        self.current[1][idx].record()
        if idx == 3:
            self.pending.append(self.current)
            self.current = None
# VIME_DRAFT_EVENTS_END
'''


def instrument(source):
    def insert(anchor, extra, before=False):
        nonlocal source
        if source.count(anchor) != 1:
            raise ValueError(f"Unexpected vLLM V2 runner, cannot anchor {anchor!r}")
        source = source.replace(anchor, extra + anchor if before else anchor + extra)

    insert("        self.step_timing = StepTimingCollector()\n", "        self._probe = _DraftEvents()\n")
    insert("        self.step_timing.forward_start()\n",
           "        self._probe.start(batch_req_state, input_batch, batch_desc.cg_mode, dummy_run)\n")
    insert("        self.kv_connector.finish_forward()\n", "        self._probe.mark(1)\n", True)
    insert("        self.postprocess_sampled(\n            input_batch.idx_mapping,\n"
           "            sampler_output.sampled_token_ids,\n            num_sampled,\n"
           "            num_rejected,\n            input_batch.query_start_loc,\n        )\n",
           "        self._probe.mark(2)\n")
    insert("        if self.num_speculative_steps > 0:\n            # Spec-decode and diffusion",
           "        self._probe.mark(3)\n", True)
    return source + HELPER


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--undo", action="store_true")
    args = parser.parse_args()
    path = args.runner or Path(importlib.util.find_spec("vllm").origin).parent / "v1/worker/gpu/model_runner.py"
    path = path.resolve()
    backup = path.with_suffix(".py.vime-original")
    original = path.read_bytes()
    if args.undo:
        clean = backup.read_bytes()
        if instrument(clean.decode()).encode() != original:
            raise SystemExit("Runner changed since installation; refusing to overwrite")
        updated = clean
    else:
        if backup.exists() or b"VIME_DRAFT_EVENTS_BEGIN" in original:
            raise SystemExit("Already installed or backup exists")
        updated = instrument(original.decode()).encode()
    compile(updated, str(path), "exec")
    tmp = path.with_suffix(".py.vime-tmp")
    with tmp.open("xb") as f:
        f.write(updated)
    shutil.copymode(path, tmp)
    if not args.undo:
        shutil.copy2(path, backup)
    os.replace(tmp, path)
    if args.undo:
        backup.unlink()
    print("Restored" if args.undo else "Instrumented", path)


if __name__ == "__main__":
    main()
