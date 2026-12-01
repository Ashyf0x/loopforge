#!/usr/bin/env bash
# Container entrypoint: make sure /app/.venv is usable, then hand off.
#
# /app/.venv is a named volume (see .devcontainer/devcontainer.json) so that
# dependency installs happen on the container filesystem instead of the slow
# Windows bind mount. Docker seeds a fresh volume from the image, so normally
# the check below passes and this costs nothing. It only rebuilds the venv
# when the volume was created empty (or someone wiped it).
set -euo pipefail

if [ ! -x /app/.venv/bin/exgentic ]; then
  echo "[entrypoint] /app/.venv missing or incomplete - running 'uv sync --frozen'"
  cd /app && uv sync --frozen
fi

exec "$@"
