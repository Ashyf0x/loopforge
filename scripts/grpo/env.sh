#!/usr/bin/env bash
# Shared paths for the GRPO / rejection-sampling pipeline.
#
# Source it from any script in this directory:
#
#     . "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
#
# Every value is a default: an already-exported variable always wins, so a
# different host only needs `export GRPO_HOME=...` (or the individual paths)
# instead of editing the scripts. The defaults reproduce the /root/dh layout
# the pipeline was originally written against on the 208 host.
#
# Python scripts read the SAME values through paths.py, which mirrors this
# file. Keep the two in sync.

# --- where things live ----------------------------------------------------
# Root of the model / agent workspace ("dh" on 208).
: "${GRPO_HOME:=/root/dh}"

# This script directory, autodetected: the scripts work from a git checkout
# (…/exgentic/scripts/grpo) as well as from the legacy deployed copy
# (/root/dh/tau2-grpo), so nothing here has to be edited after syncing.
GRPO_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The exgentic checkout that contains these scripts.
GRPO_REPO_ROOT="$(cd "$GRPO_SCRIPTS_DIR/../.." && pwd)"

: "${AGENT_DIR:=$GRPO_HOME/Agent}"
# Local tau2 v0.1.3 checkout used as the install source (GitHub is blocked
# from 208, so requirements.txt points here).
: "${TAU2_SRC:=$AGENT_DIR/tau2-bench-013}"
: "${TAU2_DATA_DIR:=$TAU2_SRC/data}"
: "${TRAINING_DATA_DIR:=$AGENT_DIR/training-data}"
: "${BASE_MODEL:=$AGENT_DIR/models/Qwen3-8B}"

# --- python environments --------------------------------------------------
# conda env holding TRL + tau2 (rollouts, probes, rollout collection).
: "${GRPO_PY:=$GRPO_HOME/miniconda3/envs/grpo/bin/python}"
# vLLM serving / rollout server environment.
: "${VLLM_ENV:=$AGENT_DIR/vllm-env}"
# LLaMA-Factory environment used for SFT.
: "${TRAIN_ENV:=$AGENT_DIR/train-env}"
: "${LLAMAFACTORY_CLI:=$TRAIN_ENV/bin/llamafactory-cli}"

# --- outputs --------------------------------------------------------------
# Run directories, logs and eval results.
: "${GRPO_OUT_ROOT:=$GRPO_HOME/tau2-grpo}"
: "${SFT_OUTPUT_DIR:=$GRPO_HOME/sft-outputs/qwen3-8b-rs-retail}"
: "${RS_COLLECT_DIR:=$GRPO_OUT_ROOT/rs-collect}"

# --- serving --------------------------------------------------------------
# Port the rollout vLLM listens on (see start_rollout_vllm.sh).
: "${ROLLOUT_PORT:=8010}"
: "${ROLLOUT_URL:=http://localhost:$ROLLOUT_PORT}"
: "${OPENAI_BASE_URL:=http://localhost:$ROLLOUT_PORT/v1}"
: "${OPENAI_API_BASE:=http://localhost:$ROLLOUT_PORT/v1}"
: "${OPENAI_API_KEY:=no-key}"

export GRPO_HOME GRPO_SCRIPTS_DIR GRPO_REPO_ROOT \
       AGENT_DIR TAU2_SRC TAU2_DATA_DIR TRAINING_DATA_DIR BASE_MODEL \
       GRPO_PY VLLM_ENV TRAIN_ENV LLAMAFACTORY_CLI \
       GRPO_OUT_ROOT SFT_OUTPUT_DIR RS_COLLECT_DIR \
       ROLLOUT_PORT ROLLOUT_URL OPENAI_BASE_URL OPENAI_API_BASE OPENAI_API_KEY
