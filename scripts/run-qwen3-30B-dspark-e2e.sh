#!/usr/bin/env bash
# Single-node 4+4 H20, existing Ray cluster. Run once per setting.
set -eo pipefail
cd "$(dirname "$0")/.."
ROOT=${ROOT:-/workspace/work/e2e_focus}
TARGET=${TARGET:-/data/weights/Qwen3-30B-A3B}
DSPARK=${DSPARK:-/data/weights/CMB-Qwen3-30B-A3B-DSpark-preview}
DATA=${DATA:-$ROOT/datasets/dapo-math-17k/dapo-math-17k.jsonl}
OV=${VIME_DRAFT_OVERLAP:-1}
ROUNDS=${ROUNDS:-5}
[[ $OV =~ ^[01]$ && $ROUNDS =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir -p "$ROOT"
OUT=$(mktemp -d "$ROOT/dspark-ov$OV.XXXXXXXX")
mkdir -p "$OUT/actor"
echo "Output $OUT"
source scripts/models/qwen3-30B-A3B.sh
unset VIME_NSYS_VERSION CUDA_LAUNCH_BLOCKING
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
export VIME_DRAFT_OVERLAP="$OV" NCCL_NVLS_ENABLE=0
if nvidia-smi topo -m | grep -E 'NV[0-9]+' >/dev/null; then export NCCL_NVLS_ENABLE=1; fi
export PYTHONPATH="$PWD:/root/Megatron-LM"
RT=$(python3 - <<'PY'
import json, os
env = {key: os.environ[key] for key in ("PYTHONPATH", "VIME_DRAFT_OVERLAP", "NCCL_NVLS_ENABLE")}
env.update(VIME_ACCELERATOR="cuda", CUDA_DEVICE_MAX_CONNECTIONS="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
           VIME_PROMPT_PREFETCH="0", VIME_DRAFT_EVENTS="0", VIME_SEND_TIMERS="0", CUDA_LAUNCH_BLOCKING="0",
           PYTHONUNBUFFERED="1", MASTER_ADDR="127.0.0.1")
print(json.dumps({"env_vars": env}))
PY
)
spec=$(python3 -c 'import json,sys; print(json.dumps(dict(method="dspark",model=sys.argv[1],num_speculative_tokens=3)))' "$DSPARK")
args=(
    --actor-num-nodes 1 --actor-num-gpus-per-node 4 --rollout-num-gpus 4
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "$TARGET" --load "$TARGET" --ref-load "$TARGET" --no-load-optim
    --prompt-data "$DATA" --input-key prompt --label-key label
    --apply-chat-template --apply-chat-template-kwargs '{"enable_thinking":false}'
    --rollout-shuffle --rm-type deepscaler
    --num-rollout "$ROUNDS" --rollout-batch-size 32 --n-samples-per-prompt 8
    --rollout-max-response-len 2048 --rollout-temperature 1 --global-batch-size 256 --balance-data
    --tensor-model-parallel-size 4 --sequence-parallel --pipeline-model-parallel-size 1
    --context-parallel-size 1 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --use-dynamic-batch-size --log-probs-chunk-size 1024 --max-tokens-per-gpu 16384 --micro-batch-size 1
    --advantage-estimator grpo
    --pg-loss-type reinforce --use-tis --tis-clip-low 0 --tis-clip 2
    --disable-grpo-std-normalization --calculate-per-token-loss
    --use-kl-loss --kl-loss-coef 0 --kl-loss-type low_var_kl --kl-coef 0 --entropy-coef 0
    --eps-clip 0.2 --eps-clip-high 0.28
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98
    --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
    --no-gradient-accumulation-fusion
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32 --attention-backend flash
    --rollout-num-gpus-per-engine 4 --vllm-gpu-memory-utilization 0.7
    --vllm-max-num-seqs 32 --vllm-max-num-batched-tokens 16384 --vllm-max-model-len 8192
    --vllm-speculative-config "$spec"
    --enable-external-draft-training --draft-algorithm dspark --draft-model-path "$DSPARK"
    --draft-dspark-max-anchors 512 --draft-dspark-loss-fn '{"ce":0.1,"tv":0.9}'
    --draft-max-samples-per-rollout-per-dp 16 --draft-max-tokens-per-rollout-per-dp 16384
    --draft-hidden-window-tokens 512 --draft-train-steps-per-trigger 10 --draft-batch-size-per-gpu 1
    --draft-collect-interval 1 --draft-train-interval 1 --draft-publish-interval 1
    --draft-save-interval 100 --save "$OUT/actor" --save-interval 100
    --update-weight-mode full --update-weight-transport nccl
)
ray job submit --address=http://127.0.0.1:8265 --runtime-env-json="$RT" --working-dir "$PWD" \
    -- python3 train.py "${args[@]}" 2>&1 | tee "$OUT/job.log"
