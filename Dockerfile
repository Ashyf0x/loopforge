# syntax=docker/dockerfile:1
#
# exgentic development / evaluation image.
#
# Deliberately a *development* image, not a packaged runtime: it carries the
# project's Python dependencies (main + dev groups), git/git-lfs (tau2 and
# appworld install steps shell out to them) and bash. It does NOT carry any
# benchmark environment — exgentic installs those at run time into
# ~/.exgentic, which is a named volume, so they survive rebuilds.
#
# Python 3.12 matches the CI matrix (3.11 / 3.12) and the version the venv
# runner was last validated on. Debian slim (glibc) rather than alpine:
# litellm / grpcio / opentelemetry ship manylinux wheels only, and every
# benchmark setup.sh assumes apt.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Copy instead of hardlink: the project may live on a bind mount that
    # cannot hardlink across filesystems.
    UV_LINK_MODE=copy \
    # Never download a second interpreter — use the one in the base image.
    UV_PYTHON_DOWNLOADS=never \
    # Where `uv sync` puts the project environment.
    UV_PROJECT_ENVIRONMENT=/app/.venv

# git + git-lfs: exgentic's benchmark installers clone and pull LFS data.
# openssh-client: private git remotes. ca-certificates + curl: TLS and the
#   health/API calls the tooling makes.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        git-lfs \
        openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && git lfs install --system

# Pinned to the version the environments were last validated with in WSL.
RUN pip install --no-cache-dir "uv==0.13.7"

WORKDIR /app

# --- Layer 1: dependencies only -------------------------------------------
# Cached until pyproject.toml or uv.lock changes, so a normal source edit
# never triggers a re-download.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

# --- Layer 2: the package itself ------------------------------------------
# hatch-vcs has no .git here (excluded by .dockerignore), so the version
# falls back to the pyproject fallback-version. Harmless for development.
COPY src/ src/
RUN uv sync --frozen

ENV PATH="/app/.venv/bin:${PATH}"

# `bash -l` sources /etc/profile, which resets PATH and drops the ENV above.
# Keep the venv first for interactive/login shells too (Container Agent
# terminals, `docker exec -it ... bash -l`, Dev Container shells).
RUN printf '%s\n' 'export PATH="/app/.venv/bin:${PATH}"' \
        > /etc/profile.d/exgentic-venv.sh \
    && chmod 0644 /etc/profile.d/exgentic-venv.sh

COPY docker/entrypoint.sh /usr/local/bin/exgentic-entrypoint
RUN chmod 0755 /usr/local/bin/exgentic-entrypoint

ENTRYPOINT ["/usr/local/bin/exgentic-entrypoint"]
CMD ["bash"]
