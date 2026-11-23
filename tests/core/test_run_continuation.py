# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

"""A crashed session must not abort the rest of the run.

Historically, any exception escaping a session thread re-raised out of the
executor loop, cancelling every pending session.  One dead task then
destroyed the other N-1 results (observed in the 2026-11-23 tau2 base50
baseline: a sim context-window overflow killed the whole run).

Both execution modes must now:
  * record a per-session failure and keep draining the remaining tasks, and
  * still stop early (without re-raising) when a real cancel arrives,
    which is the pre-existing RunCancelError contract.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

from exgentic.core.orchestrator.execution import (
    _execute_sessions_parallel,
    _execute_sessions_serial,
)
from exgentic.core.orchestrator.termination import RunCancelError
from exgentic.core.types import SessionConfig


def _configs(n: int) -> list[SessionConfig]:
    return [
        SessionConfig(
            benchmark="gsm8k",
            agent="agentcore",
            task_id=f"task-{i}",
            model="openai/fake",
        )
        for i in range(n)
    ]


def test_serial_continues_after_a_crashed_session(monkeypatch):
    """Serial mode: one failing task must not void the remaining N-1."""
    seen: list[str] = []
    tracker = MagicMock()

    def fake_run(*, session_config, tracker, log):
        if session_config.task_id == "task-1":
            raise RuntimeError("sim context overflow")
        seen.append(session_config.task_id)

    monkeypatch.setattr(
        "exgentic.core.orchestrator.execution._run_task_with_lock", fake_run,
    )
    had_error = _execute_sessions_serial(
        session_configs=_configs(3), tracker=tracker, log=logging.getLogger(),
    )
    assert seen == ["task-0", "task-2"], "tasks after a crash must still run"
    assert had_error is True
    assert tracker.on_run_error.called


def test_serial_still_stops_on_cancel(monkeypatch):
    """Cancel semantics are unchanged: stop the loop, record, do not re-raise."""
    seen: list[str] = []
    tracker = MagicMock()

    def fake_run(*, session_config, tracker, log):
        if session_config.task_id == "task-1":
            raise RunCancelError()
        seen.append(session_config.task_id)

    monkeypatch.setattr(
        "exgentic.core.orchestrator.execution._run_task_with_lock", fake_run,
    )
    had_error = _execute_sessions_serial(
        session_configs=_configs(3), tracker=tracker, log=logging.getLogger(),
    )
    assert seen == ["task-0"], "tasks after a cancel must not run"
    assert had_error is True
    assert tracker.on_run_error.called


def test_parallel_continues_after_a_crashed_session(monkeypatch):
    """Parallel mode: one failed future must not cancel the pending ones."""
    seen: list[str] = []
    tracker = MagicMock()

    def fake_run(*, session_config, tracker, log):
        if session_config.task_id == "task-0":
            raise RuntimeError("sim context overflow")
        seen.append(session_config.task_id)

    monkeypatch.setattr(
        "exgentic.core.orchestrator.execution._run_task_with_lock", fake_run,
    )
    had_error = _execute_sessions_parallel(
        session_configs=_configs(3), tracker=tracker, max_workers=2,
        log=logging.getLogger(),
    )
    assert sorted(seen) == ["task-1", "task-2"], "pending sessions must still run"
    assert had_error is True
    assert tracker.on_run_error.called
