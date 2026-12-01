# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

"""Shared path defaults for the GRPO pipeline.

Mirrors env.sh for the Python entry points, which are often run on their own
(`python probe_rewards.py`) rather than through a shell wrapper. Every value
can be overridden from the environment; the defaults reproduce the /root/dh
layout the pipeline was written against on the 208 host.

Keep this file and env.sh in sync.
"""

import os

GRPO_HOME = os.environ.get("GRPO_HOME", "/root/dh")
AGENT_DIR = os.environ.get("AGENT_DIR", os.path.join(GRPO_HOME, "Agent"))
TAU2_SRC = os.environ.get("TAU2_SRC", os.path.join(AGENT_DIR, "tau2-bench-013"))
TAU2_DATA_DIR = os.environ.get("TAU2_DATA_DIR", os.path.join(TAU2_SRC, "data"))
TRAINING_DATA_DIR = os.environ.get("TRAINING_DATA_DIR", os.path.join(AGENT_DIR, "training-data"))
BASE_MODEL = os.environ.get("BASE_MODEL", os.path.join(AGENT_DIR, "models", "Qwen3-8B"))
GRPO_OUT_ROOT = os.environ.get("GRPO_OUT_ROOT", os.path.join(GRPO_HOME, "tau2-grpo"))
SFT_OUTPUT_DIR = os.environ.get("SFT_OUTPUT_DIR", os.path.join(GRPO_HOME, "sft-outputs", "qwen3-8b-rs-retail"))
RS_COLLECT_DIR = os.environ.get("RS_COLLECT_DIR", os.path.join(GRPO_OUT_ROOT, "rs-collect"))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

# tau2 itself reads TAU2_DATA_DIR from the environment, so publish the
# resolved default before anything imports tau2.
os.environ.setdefault("TAU2_DATA_DIR", TAU2_DATA_DIR)
