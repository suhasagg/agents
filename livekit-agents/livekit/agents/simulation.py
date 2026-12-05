from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, Union

from livekit.protocol import agent_simulation as proto

if TYPE_CHECKING:
    from .job import JobContext

# Re-export the generated proto messages as the canonical scenario types.
Scenario = proto.Scenario
ScenarioGroup = proto.ScenarioGroup
SimulationRun = proto.SimulationRun
SimulationDispatch = proto.SimulationDispatch
SimulationMode = proto.SimulationMode

# Decoded form of a Scenario's `userdata` (arbitrary JSON). On the wire it is a
# JSON-encoded string; in a scenarios.yaml it is written as a nested mapping.
ScenarioUserdata: TypeAlias = dict[str, Union["ScenarioUserdata", Any]]

__all__ = [
    "Scenario",
    "ScenarioGroup",
    "SimulationRun",
    "SimulationDispatch",
    "SimulationMode",
    "ScenarioUserdata",
    "SimulationVerdict",
    "SimulationAssertion",
    "SimulationContext",
]


@dataclass
class SimulationVerdict:
    """A pass/fail verdict for a scenario, with a human-readable reason."""

    success: bool
    reason: str


@dataclass(frozen=True)
class SimulationAssertion:
    """A local failure record. Details are stored as immutable JSON text."""

    check_id: str
    reason: str
    details_json: str

    @property
    def details(self) -> dict[str, Any]:
        """Return a fresh copy of the explicitly supplied JSON object."""
        return json.loads(self.details_json)


class SimulationContext:
    """Passed to the ``on_simulation_end`` callback while running under a simulation.

    Carries two verdicts, both recorded for the run:
      - :attr:`simulator_verdict`: the simulator's verdict (its LLM judgment of the chat).
      - :attr:`user_verdict`: your own veto, set via :meth:`fail` from richer checks
        (e.g. comparing mock backend state against the benchmark target in
        ``scenario.userdata``). The effective result is the AND of the two: your check
        can fail a run the simulator passed, but it can never rescue one, so there is
        no ``success()``; not calling :meth:`fail` leaves the simulator's verdict to stand.

    Use :attr:`job_context` to reach the running session and the room.
    """

    def __init__(self, dispatch: proto.SimulationDispatch, job_ctx: JobContext) -> None:
        self._dispatch = dispatch
        self._scenario = dispatch.scenario
        self._job_ctx = job_ctx
        self._run: proto.SimulationRun | None = None
        self._simulator_verdict: SimulationVerdict | None = None
        self._user_verdict: SimulationVerdict | None = None
        self._assertions: list[SimulationAssertion] = []

    @property
    def scenario(self) -> proto.Scenario:
        return self._scenario

    @property
    def simulation_mode(self) -> int:
        """How the simulated user interacts with the agent (text chat or audio).
        Unspecified is treated as text, since simulations predating the field
        were all text-only."""
        if self._dispatch.mode == proto.SimulationMode.SIMULATION_MODE_UNSPECIFIED:
            return proto.SimulationMode.SIMULATION_MODE_TEXT
        return self._dispatch.mode

    @property
    def simulation_run_id(self) -> str:
        """The run this session belongs to. Available as soon as the entrypoint runs,
        unlike :attr:`simulation_run`, which the framework only fills in at the end."""
        return self._dispatch.simulation_run_id

    @property
    def simulation_job_id(self) -> str:
        """The run job (one scenario) behind this session, likewise available up front."""
        return self._dispatch.job_id

    @property
    def simulation_run(self) -> proto.SimulationRun | None:
        """The run, or ``None`` before the simulation ends.

        Carries only :attr:`~SimulationRun.id` today, so every other field reads as its
        protobuf default (no jobs, a pending status, zero counts) rather than as the
        run's real state: nothing on the finalize message carries more. Prefer
        :attr:`simulation_run_id`, which is the same id and is available from the
        entrypoint.
        """
        return self._run

    @property
    def simulator_verdict(self) -> SimulationVerdict:
        """The simulator's verdict (its LLM judgment of the conversation). Read-only;
        recorded alongside your :attr:`user_verdict`.

        Only available once the simulation has ended, i.e. inside ``on_simulation_end``.
        Raises :class:`RuntimeError` if accessed earlier (e.g. from the entrypoint).
        """
        if self._simulator_verdict is None:
            raise RuntimeError(
                "simulator_verdict is only available inside on_simulation_end "
                "(after the simulation completes)"
            )
        return self._simulator_verdict

    @property
    def job_context(self) -> JobContext:
        """The :class:`JobContext` for this run; use it to reach the running session
        (``job_context.primary_session``), the room, and other job state."""
        return self._job_ctx

    def _begin_finalize(
        self,
        *,
        simulator_verdict: SimulationVerdict,
        run: proto.SimulationRun | None,
    ) -> None:
        """Internal: populate the simulator verdict / run before on_simulation_end."""
        self._simulator_verdict = simulator_verdict
        self._run = run

    def userdata(self) -> ScenarioUserdata:
        """The scenario's ``userdata`` decoded from its JSON string (``{}`` if empty)."""
        if not self._scenario.userdata:
            return {}
        data: ScenarioUserdata = json.loads(self._scenario.userdata)
        return data

    def fail(
        self,
        reason: str = "",
        *,
        check_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Veto this run from your own checks (e.g. final DB state diverged).

        The effective result is the AND of both verdicts, so this can only fail a run
        the simulator passed, never rescue one. The simulator's verdict is still
        reported. The last call wins for the legacy verdict. Supplying a
        check_id also records a local structured assertion (up to 64).
        Explicit details must be JSON serializable and at most 4096 UTF-8 bytes.
        No structured details are sent to the simulation service by this API.
        """
        if details is not None and check_id is None:
            raise ValueError("details require a check_id")
        if check_id is not None:
            if not check_id.strip() or len(check_id) > 128:
                raise ValueError("check_id must contain 1 to 128 characters")
            if len(self._assertions) >= 64:
                raise ValueError("at most 64 structured assertions are supported")
            if len(reason.encode("utf-8")) > 4096:
                raise ValueError("structured assertion reason exceeds 4096 bytes")
            try:
                encoded = json.dumps(details if details is not None else {}, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("details must be JSON serializable") from exc
            if len(encoded.encode("utf-8")) > 4096:
                raise ValueError("details exceed 4096 bytes")
            self._assertions.append(SimulationAssertion(check_id, reason, encoded))
        self._user_verdict = SimulationVerdict(success=False, reason=reason)

    @property
    def assertions(self) -> tuple[SimulationAssertion, ...]:
        """Structured local failures, in the order they were recorded."""
        return tuple(self._assertions)

    @property
    def user_verdict(self) -> SimulationVerdict | None:
        """Your veto set via :meth:`fail`, or None if you didn't veto the run."""
        return self._user_verdict
