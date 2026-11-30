#!/usr/bin/env bash
set -xeuo pipefail

# Single-node Qwen3.5 smoke recipe on the Megatron actor.
# Rollout stays on vLLM. The actor uses Megatron-Bridge plus MindSpeed on NPU.
# Qwen3.5 Gated DeltaNet on this stack uses the Ascend GDN kernels.

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-16}
START_RAY=${START_RAY:-True}
RAY_GCS_ADDRESS=${RAY_GCS_ADDRESS:-"127.0.0.1:6379"}
RAY_ADDRESS=${RAY_ADDRESS:-"http://127.0.0.1:8265"}

# Make both the driver and Ray job workers select the Ascend platform. The
# resource name used by verl is derived from this platform, not only from the
# trainer.device Hydra value.
export DEVICE=${DEVICE:-npu}
export VERL_PLATFORM=${VERL_PLATFORM:-huawei}
# Some container launchers export LOCAL_RANK as the full visible-device list
# (for example "0,1,...,15"). vLLM parses LOCAL_RANK with int() while the
# engine workers start, so a comma-separated value crashes rollout. Ray and
# Megatron assign a per-worker rank after the cluster is up.
unset LOCAL_RANK RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK MASTER_ADDR MASTER_PORT
# Keep Ray and verl in the same manual device-binding mode. The current verl
# worker checks whether this variable exists, so "0" would still enable the
# manual path while Ray interprets it as disabled.
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

# Make all local Ascend devices visible by default. Override this when running
# on a subset of cards, for example ASCEND_RT_VISIBLE_DEVICES=0,1,2,3.
if [[ -z "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
    visible_npus=""
    for ((npu_index = 0; npu_index < NGPUS_PER_NODE; npu_index++)); do
        visible_npus+="${visible_npus:+,}${npu_index}"
    done
    export ASCEND_RT_VISIBLE_DEVICES="${visible_npus}"
fi

project_name=${PROJECT_NAME:-"Uni-Agent-Qwen3.5-0.8B-megatron-npu-smoke"}
exp_name=${EXP_NAME:-"$(date +%Y%m%d%H%M%S)_exp"}

RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
# /tmp is a 10G overlay. General temp files and the Ray session both stay
# under the notebook-local directory, outside the uni-agent git checkout.
TMP_ROOT=${TMP_ROOT:-/home/naie/work/tmp_no_sync}
RAY_TEMP_DIR=${RAY_TEMP_DIR:-${TMP_ROOT}/ray_tmp}
export TMPDIR=${TMPDIR:-${TMP_ROOT}/tmp}
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export RAY_TMPDIR="${RAY_TEMP_DIR}"
mkdir -p "${TMPDIR}" "${RAY_TEMP_DIR}"
MODEL_PATH=${MODEL_PATH:-"${RAY_DATA_HOME}/model/Qwen3-0.6B"}
RUNTIME_ENV=${RUNTIME_ENV:-"examples/quickstart/training/runtime_env_npu_smoke.yaml"}
TASK_CONFIG=${TASK_CONFIG:-"examples/quickstart/training/task_config_react_npu_smoke.yaml"}

# If TRAIN_FILE / TEST_FILE are not supplied, make tiny files from the normal
# Uni-Agent parquet files before submitting the Ray job.
TRAIN_FILE=${TRAIN_FILE:-"${RAY_DATA_HOME}/input/data/uni_agent/npu_smoke_train.parquet"}
TEST_FILE=${TEST_FILE:-"${RAY_DATA_HOME}/input/data/uni_agent/npu_smoke_test.parquet"}
SOURCE_TRAIN_FILE=${SOURCE_TRAIN_FILE:-"${RAY_DATA_HOME}/input/data/uni_agent/swe_rebench_filtered.parquet"}
SOURCE_TEST_FILE=${SOURCE_TEST_FILE:-"${SOURCE_TRAIN_FILE}"}
SMOKE_TRAIN_ROWS=${SMOKE_TRAIN_ROWS:-1}
SMOKE_TEST_ROWS=${SMOKE_TEST_ROWS:-1}

CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/input/ckpts/${project_name}/${exp_name}"}
AGENT_LOG_DIR=${AGENT_LOG_DIR:-"${RAY_DATA_HOME}/input/logs/${project_name}/${exp_name}"}

# Generic Qwen3 uses a different tool-call format from Qwen3-Coder.
TOOL_PARSER=${TOOL_PARSER:-"hermes"}
GATEWAY_COUNT=${GATEWAY_COUNT:-1}
CONCURRENCY=${CONCURRENCY:-1}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-"$(basename "${MODEL_PATH}")"}

# Keep Qwen3's thinking mode off for the first tool-calling smoke test. Set to
# True if you specifically want to test reasoning-mode chat templates.
ENABLE_THINKING=${ENABLE_THINKING:-False}

rollout_mode=${ROLLOUT_MODE:-"async"}
rollout_name=${ROLLOUT_NAME:-"vllm"}

# Standard GRPO baseline; no router replay or rollout correction in smoke mode.
adv_estimator=${ADV_ESTIMATOR:-grpo}
loss_mode=${LOSS_MODE:-vanilla}
use_kl_in_reward=${USE_KL_IN_REWARD:-False}
kl_coef=${KL_COEF:-0.0}
use_kl_loss=${USE_KL_LOSS:-False}
kl_loss_coef=${KL_LOSS_COEF:-0.0}
clip_ratio_low=${CLIP_RATIO_LOW:-0.2}
clip_ratio_high=${CLIP_RATIO_HIGH:-0.28}

# Qwen3.5-0.8B's native window is 262144 tokens. Claude Code's system prompt and
# tool schema alone are about 21k tokens, so the Gateway capacity
# (prompt_length + response_length) must clear that before any generation.
# The actor update computes entropy in chunks instead of one vocab-wide softmax.
max_prompt_length=${MAX_PROMPT_LENGTH:-22016}
max_response_length=${MAX_RESPONSE_LENGTH:-2048}
# Stop a stuck Claude session so one rollout cannot hold the trainer step.
SESSION_TIMEOUT_SECONDS=${SESSION_TIMEOUT_SECONDS:-1800}
actor_ppo_max_token_len=$((max_prompt_length + max_response_length))
infer_ppo_max_token_len=$((max_prompt_length + max_response_length))

# Dense-model parallelism: one NPU by default. Increase only after the one-NPU
# path works; USP and TP must divide the available NPU topology.
# VeOmni FSDP2 (world size > 1) materializes weights from a meta module and
# rejects init_device=npu. A single NPU disables FSDP and requires a real device.
if [[ -n "${INIT_DEVICE:-}" ]]; then
    init_device=${INIT_DEVICE}
elif (( NNODES * NGPUS_PER_NODE > 1 )); then
    init_device=meta
else
    init_device=npu
fi
if [[ -n "${PARAM_OFFLOAD:-}" ]]; then
    param_offload=${PARAM_OFFLOAD}
elif (( NNODES * NGPUS_PER_NODE > 1 )); then
    param_offload=True
else
    # With one NPU VeOmni uses the non-sharded path. Its parameter offload
    # helper calls model.reshard(), which is only available after FSDP wrap.
    param_offload=False
fi
if [[ -n "${OFFLOAD:-}" ]]; then
    offload=${OFFLOAD}
elif (( NNODES * NGPUS_PER_NODE > 1 )); then
    offload=True
else
    # The base engine also requires model parameters and gradient buffers to
    # move together; optimizer offload is therefore disabled on the NO_SHARD
    # single-NPU path.
    offload=False
fi
usp_size=${USP_SIZE:-1}
gen_tp=${GEN_TP:-1}
infer_dp=${INFER_DP:-1}
# Megatron Gated DeltaNet on this host has no fla_npu package. Packed THD
# sequences need that kernel, so the smoke uses padded BSHD and the PyTorch
# GDN implementation.
use_dynamic_bsz=${USE_DYNAMIC_BSZ:-False}
use_remove_padding=${USE_REMOVE_PADDING:-False}
attn_impl=${ATTN_IMPL:-flash_attention_2}
rollout_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.60}

# Small colocate_async batch. This still performs rollout, reward, and update.
train_prompt_bsz=${TRAIN_PROMPT_BSZ:-1}
n_resp_per_prompt=${N_RESP_PER_PROMPT:-2}
train_prompt_mini_bsz=${PPO_MINI_BATCH_SIZE:-1}
num_warmup_batches=${NUM_WARMUP_BATCHES:-1}
test_freq=${TEST_FREQ:-1}

if [[ ! -f "${TRAIN_FILE}" ]]; then
    python3 examples/quickstart/training/make_npu_smoke_data.py \
        --source "${SOURCE_TRAIN_FILE}" \
        --target "${TRAIN_FILE}" \
        --rows "${SMOKE_TRAIN_ROWS}"
fi

if [[ ! -f "${TEST_FILE}" ]]; then
    python3 examples/quickstart/training/make_npu_smoke_data.py \
        --source "${SOURCE_TEST_FILE}" \
        --target "${TEST_FILE}" \
        --rows "${SMOKE_TEST_ROWS}"
fi

if [[ "${START_RAY}" == "True" ]]; then
    if ! ray status --address="${RAY_GCS_ADDRESS}" >/dev/null 2>&1; then
        total_npus=$((NNODES * NGPUS_PER_NODE))
        # This notebook's cgroup is 128G. Ray's default object store is tens of
        # gigabytes, and 4B cudagraph capture then crosses Ray's 95% kill line.
        object_store_args=()
        if [[ -n "${OBJECT_STORE_MEMORY:-}" ]]; then
            object_store_args+=(--object-store-memory "${OBJECT_STORE_MEMORY}")
        fi
        ray start --head \
            --temp-dir "${RAY_TEMP_DIR}" \
            --port=6379 \
            --dashboard-host=0.0.0.0 \
            --include-dashboard=true \
            --resources="{\"NPU\": ${total_npus}}" \
            --disable-usage-stats \
            "${object_store_args[@]}"
    else
        if ! ray status --address="${RAY_GCS_ADDRESS}" 2>/dev/null | grep -q "NPU"; then
            echo "Existing Ray cluster at ${RAY_GCS_ADDRESS} has no NPU resource." >&2
            echo "Stop that stale cluster, then rerun this script: ray stop -f" >&2
            exit 1
        fi
        echo "Ray NPU cluster already running at ${RAY_GCS_ADDRESS}."
    fi
fi

# Fail before submitting a long-running job if this container cannot expose
# Ascend to the exact verl installation that Ray will import.
python3 -c '
import torch
import torch_npu  # noqa: F401
from verl.plugin.platform import get_platform

platform = get_platform()
print(f"verl platform: {platform.__class__.__name__}, device={platform.device_name}, ray_resource={platform.ray_resource_name()}")
assert platform.device_name == "npu", platform.device_name
assert platform.ray_resource_name() == "NPU", platform.ray_resource_name()
assert torch.npu.is_available(), "torch.npu.is_available() is false"
'

ray job submit --address "${RAY_ADDRESS}" --no-wait --runtime-env "${RUNTIME_ENV}" \
    -- env RAY_OVERRIDE_JOB_RUNTIME_ENV=1 \
    python3 -m verl.trainer.main_ppo \
    trainer.use_v1=True \
    trainer.v1.trainer_mode=colocate_async \
    trainer.v1.colocate_async.num_warmup_batches=${num_warmup_batches} \
    transfer_queue.enable=True \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.prompt_key=prompt \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_prompt_bsz} \
    data.return_raw_chat=True \
    +data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=${use_remove_padding} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    model_engine=megatron \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    actor_rollout_ref.actor.megatron.vanilla_mbridge=False \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.context_parallel_size=1 \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.sequence_parallel=False \
    actor_rollout_ref.actor.megatron.param_offload=${param_offload} \
    actor_rollout_ref.actor.megatron.optimizer_offload=${offload} \
    actor_rollout_ref.actor.megatron.dtype=bfloat16 \
    actor_rollout_ref.actor.megatron.use_remove_padding=${use_remove_padding} \
    actor_rollout_ref.actor.checkpoint.strict=False \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_triton_gdn=False \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_gdn=False \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1 \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=1 \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=1 \
    actor_rollout_ref.ref.megatron.context_parallel_size=1 \
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=1 \
    actor_rollout_ref.ref.megatron.param_offload=${param_offload} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    ++actor_rollout_ref.rollout.multi_turn.format=${TOOL_PARSER} \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter \
    ++actor_rollout_ref.rollout.custom.agent_framework.gateway_count=${GATEWAY_COUNT} \
    ++actor_rollout_ref.rollout.custom.agent_framework.log_dir="${AGENT_LOG_DIR}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions=${CONCURRENCY} \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.session_timeout_seconds=${SESSION_TIMEOUT_SECONDS} \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path="${TASK_CONFIG}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name="${SERVED_MODEL_NAME}" \
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_mem_util} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.data_parallel_size=${infer_dp} \
    actor_rollout_ref.rollout.prompt_length=${max_prompt_length} \
    actor_rollout_ref.rollout.response_length=${max_response_length} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.max_model_len=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.top_p=0.8 \
    actor_rollout_ref.rollout.top_k=20 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.8 \
    actor_rollout_ref.rollout.val_kwargs.top_k=20 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.nccl_timeout=9600 \
    actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER:-False} \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    reward.reward_manager.name=dapo \
    reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner \
    reward.custom_reward_function.name=score_from_runner_result \
    +reward.reward_kwargs.max_resp_len=${max_response_length} \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.val_before_train=False \
    trainer.device=npu \
    trainer.save_freq=1 \
    trainer.total_epochs=1 \
    trainer.resume_mode=auto \
    trainer.log_val_generations=1 \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.nnodes=${NNODES} \
    trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
    trainer.test_freq=${test_freq} \
    "$@"
