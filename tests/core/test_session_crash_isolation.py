# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, The Exgentic organization and its contributors.

"""A RuntimeError escaping the run loop is a session error, not a crash.

tau2 re-raises its runner-thread failure (e.g. a context-window overflow in
the user simulator) as a bare RuntimeError out of session.step().  Before
the fix that exception escaped run_session into the executor, which
cancelled every pending session; now it is recorded via on_session_error
(the infrastructure predicate choosing the agent-vs-benchmark side) and
both services are closed, so the run continues.
"""

from __future__ import annotations

import pytest

from exgentic.core.context import Context, set_context
from exgentic.core.orchestrator.observer import Observer
from exgentic.core.orchestrator.session import run_session
from exgentic.core.orchestrator.termination import BenchmarkError
from exgentic.core.orchestrator.tracker import Tracker
from exgentic.core.types import Action, Observation


class StubAction(Action):
    def to_action_list(self):
        return [self]


class StubObservation(Observation):
    text: str = "ok"

    def to_observation_list(self):
        return [self]

    def is_empty(self) -> bool:
        return False


class CrashSession:
    session_id = "sess-crash"
    task_id = "task-crash"
    task = "crash task"
    actions: list = [StubAction()]
    context: dict = {"k": "v"}

    def __init__(self):
        self.closed = False

    def start(self):
        return StubObservation()

    def done(self):
        return False

    def step(self, action):
        raise RuntimeError("runner thread died: context window exceeded")

    def close(self):
        self.closed = True


class CountingAgentInstance:
    agent_id = "agent-001"

    def __init__(self):
        self.closed = False

    def start(self, *, task, context, actions):
        pass

    def react(self, observation):
        return StubAction()

    def close(self):
        self.closed = True

    def get_cost(self):
        return {"total": 0.0}


class CountingAgent:
    def __init__(self, instance):
        self.instance = instance

    def get_instance(self, session_id):
        return self.instance


@pytest.fixture()
def ctx(tmp_path):
    c = Context(run_id="test-run", output_dir=str(tmp_path), cache_dir=str(tmp_path))
    set_context(c)
    yield c
    set_context(None)


def test_run_session_records_session_error_on_runtime_error(ctx):
    """run_session records the failure, closes both services, and returns."""
    errors: list = []

    class RecordingObserver(Observer):
        def on_session_error(self, session, error):
            errors.append(error)

    session = CrashSession()
    agent_instance = CountingAgentInstance()

    run_session(
        session_config=object(),
        session=session,
        agent=CountingAgent(agent_instance),
        tracker=Tracker(observers=[RecordingObserver()], use_defaults=False),
    )
    assert len(errors) == 1
    assert isinstance(errors[0], BenchmarkError)
    assert "context window exceeded" in str(errors[0].error)
    assert session.closed is True
    assert agent_instance.closed is True
