from unittest.mock import Mock

import pytest

from livekit.agents.simulation import SimulationContext, SimulationDispatch, SimulationVerdict

pytestmark = pytest.mark.unit


def test_structured_assertions_preserve_legacy_veto() -> None:
    ctx = SimulationContext(SimulationDispatch(), Mock())
    ctx._begin_finalize(simulator_verdict=SimulationVerdict(False, "simulator failed"), run=None)
    payload = {"expected": 1, "actual": 0}
    ctx.fail("booking missing", check_id="booking", details=payload)
    payload["actual"] = 1
    ctx.fail("payment missing", check_id="payment")
    assert [record.check_id for record in ctx.assertions] == ["booking", "payment"]
    assert ctx.assertions[0].details == {"expected": 1, "actual": 0}
    assert ctx.user_verdict == SimulationVerdict(False, "payment missing")
    assert not ctx.simulator_verdict.success
    ctx.fail("legacy failure")
    assert len(ctx.assertions) == 2
    assert ctx.user_verdict == SimulationVerdict(False, "legacy failure")


def test_invalid_assertion_leaves_state_unchanged() -> None:
    ctx = SimulationContext(SimulationDispatch(), Mock())
    ctx.fail("original")
    for details in ({"bad": object()}, {"bad": float("nan")}, {"large": "x" * 5000}):
        with pytest.raises(ValueError):
            ctx.fail("invalid", check_id="test", details=details)
    assert ctx.assertions == ()
    assert ctx.user_verdict == SimulationVerdict(False, "original")


def test_assertion_count_is_bounded() -> None:
    ctx = SimulationContext(SimulationDispatch(), Mock())
    for index in range(64):
        ctx.fail("failed", check_id=str(index))
    with pytest.raises(ValueError, match="64"):
        ctx.fail("overflow", check_id="overflow")
    assert len(ctx.assertions) == 64
