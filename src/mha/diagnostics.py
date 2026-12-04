"""Algorithm-independent recording of optimization diagnostics.

The recorder is deliberately passive: it never evaluates an objective function,
draws random numbers, or changes optimizer state. Adapters are responsible for
supplying trustworthy, stable agent identifiers when trajectory recording is
requested.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Any, Iterable, Mapping, Sequence
from types import MethodType


@dataclass(frozen=True)
class DiagnosticConfig:
    """Controls which diagnostic streams are collected and their limits.

    Sampling is deterministic systematic sampling: every Nth event is retained.
    A record limit is an additional hard cap; once reached, later records are
    dropped and the output explicitly reports truncation.
    """

    search_history: bool = True
    population_fitness: bool = True
    agent_trajectory: bool = False
    search_history_every: int = 1
    population_snapshot_every: int = 1
    max_search_history_records: int | None = 10_000
    max_population_snapshots: int | None = 2_000

    def __post_init__(self) -> None:
        for name in (
            "search_history",
            "population_fitness",
            "agent_trajectory",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool.")

        for name in ("search_history_every", "population_snapshot_every"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")

        for name in ("max_search_history_records", "max_population_snapshots"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Integral) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer or None.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgentSnapshot:
    """One agent state supplied by an algorithm-specific adapter."""

    agent_id: str
    position: Sequence[float]
    fitness: float


class DiagnosticRecorder:
    """Collect bounded, reproducible diagnostics for one optimization trial.

    Search history is indexed by objective-function evaluation (FE).
    Population summaries are indexed by optimizer iteration. Agent trajectories
    are available only when every recorded snapshot supplies unique stable IDs.
    The recorder trusts the adapter's identity contract; it does not infer
    identity from population ordering or geometric proximity.
    """

    SCHEMA_VERSION = "1.0"
    _VALID_STATUSES = {"success", "failed"}

    def __init__(
        self,
        config: DiagnosticConfig | None = None,
        *,
        dimension: int,
        minmax: str = "min",
    ) -> None:
        if config is None:
            config = DiagnosticConfig()
        if not isinstance(config, DiagnosticConfig):
            raise TypeError("config must be a DiagnosticConfig or None.")
        if isinstance(dimension, bool) or not isinstance(dimension, Integral) or dimension < 1:
            raise ValueError("dimension must be a positive integer.")
        if minmax not in {"min", "max"}:
            raise ValueError("minmax must be either 'min' or 'max'.")

        self.config = config
        self.dimension = int(dimension)
        self.minmax = minmax

        self._search_history: list[dict[str, Any]] = []
        self._population_fitness: list[dict[str, Any]] = []
        self._agent_trajectory: list[dict[str, Any]] = []
        self._evaluation_events_seen = 0
        self._population_events_seen = 0
        self._last_fe = 0
        self._last_iteration = -1
        self._search_truncated = False
        self._population_truncated = False
        self._trajectory_unavailable_reason: str | None = None
        self._seen_agent_ids: set[str] = set()
        self._active_agent_ids: set[str] = set()
        self._retired_agent_ids: set[str] = set()

    @staticmethod
    def _finite_number(value: Any, field: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{field} must be a real numeric value.")
        result = float(value)
        if not isfinite(result):
            raise ValueError(f"{field} must be finite.")
        return result

    def _position(self, position: Sequence[float]) -> list[float]:
        if isinstance(position, (str, bytes)):
            raise TypeError("position must be a numeric sequence.")
        try:
            values = list(position)
        except TypeError as exc:
            raise TypeError("position must be a numeric sequence.") from exc
        if len(values) != self.dimension:
            raise ValueError(
                f"position must contain exactly {self.dimension} values."
            )
        return [
            self._finite_number(value, f"position[{index}]")
            for index, value in enumerate(values)
        ]

    def record_evaluation(
        self,
        *,
        fe: int,
        position: Sequence[float],
        fitness: Real | None,
        status: str = "success",
    ) -> None:
        """Record one objective evaluation, including failed evaluations."""
        if isinstance(fe, bool) or not isinstance(fe, Integral) or fe < 1:
            raise ValueError("fe must be a positive integer.")
        if fe <= self._last_fe:
            raise ValueError("fe values must be strictly increasing.")
        if status not in self._VALID_STATUSES:
            raise ValueError("status must be 'success' or 'failed'.")
        if status == "success" and fitness is None:
            raise ValueError("successful evaluations require a fitness value.")
        if status == "failed" and fitness is not None:
            raise ValueError("failed evaluations must use fitness=None.")

        normalized_position = self._position(position)
        normalized_fitness = (
            self._finite_number(fitness, "fitness") if fitness is not None else None
        )

        self._last_fe = int(fe)
        self._evaluation_events_seen += 1
        if not self.config.search_history:
            return

        if self._evaluation_events_seen % self.config.search_history_every:
            return
        limit = self.config.max_search_history_records
        if limit is not None and len(self._search_history) >= limit:
            self._search_truncated = True
            return

        self._search_history.append(
            {
                "fe": int(fe),
                "position": normalized_position,
                "fitness": normalized_fitness,
                "status": status,
            }
        )

    @staticmethod
    def _agent_fields(agent: AgentSnapshot | Mapping[str, Any]) -> tuple[Any, Any, Any]:
        if isinstance(agent, AgentSnapshot):
            return agent.agent_id, agent.position, agent.fitness
        if isinstance(agent, Mapping):
            if "fitness" not in agent:
                raise ValueError("agent is missing required field: fitness")
            return agent.get("agent_id"), agent.get("position"), agent["fitness"]
        raise TypeError("agents must contain AgentSnapshot or mapping values.")

    def record_population(
        self,
        *,
        iteration: int,
        agents: Iterable[AgentSnapshot | Mapping[str, Any]],
    ) -> None:
        """Record population fitness summary and, when valid, agent states."""
        if (
            isinstance(iteration, bool)
            or not isinstance(iteration, Integral)
            or iteration < 0
        ):
            raise ValueError("iteration must be a non-negative integer.")
        if iteration <= self._last_iteration:
            raise ValueError("iteration values must be strictly increasing.")

        materialized = list(agents)
        if not materialized:
            raise ValueError("agents must not be empty.")

        parsed: list[dict[str, Any]] = []
        ids: list[str] = []
        fitness_values: list[float] = []
        identity_error: str | None = None

        for index, agent in enumerate(materialized):
            agent_id, position, fitness = self._agent_fields(agent)
            normalized_fitness = self._finite_number(fitness, f"agents[{index}].fitness")
            fitness_values.append(normalized_fitness)

            if self.config.agent_trajectory:
                normalized_position = None
                if position is None:
                    identity_error = (
                        identity_error
                        or "Agent trajectory requires stable IDs and positions."
                    )
                else:
                    try:
                        normalized_position = self._position(position)
                    except (TypeError, ValueError):
                        identity_error = (
                            identity_error
                            or "Agent trajectory requires valid positions."
                        )

                if (
                    isinstance(agent_id, bool)
                    or not isinstance(agent_id, (str, Integral))
                ):
                    identity_error = (
                        identity_error
                        or "Agent IDs must be non-empty strings or integers."
                    )
                else:
                    normalized_id = str(agent_id)
                    if not normalized_id:
                        identity_error = identity_error or "Agent IDs must not be empty."
                    else:
                        ids.append(normalized_id)

                if normalized_position is not None and agent_id is not None:
                    parsed.append(
                        {
                            "agent_id": str(agent_id),
                            "position": normalized_position,
                            "fitness": normalized_fitness,
                        }
                    )

        if self.config.agent_trajectory and (
            len(ids) != len(materialized) or len(set(ids)) != len(ids)
        ):
            identity_error = identity_error or "Agent IDs must be present and unique per snapshot."

        self._last_iteration = int(iteration)
        self._population_events_seen += 1
        if identity_error and self._trajectory_unavailable_reason is None:
            self._trajectory_unavailable_reason = identity_error
            # Do not expose a partial trajectory as if it were complete.
            self._agent_trajectory.clear()
            self._seen_agent_ids.clear()

        if not (
            self.config.population_fitness or self.config.agent_trajectory
        ):
            return
        if self._population_events_seen % self.config.population_snapshot_every:
            return

        limit = self.config.max_population_snapshots
        has_capacity = limit is None or (
            len(self._population_fitness if self.config.population_fitness else self._agent_trajectory)
            < limit
        )
        if not has_capacity:
            self._population_truncated = True
            return

        if self.config.population_fitness:
            count = len(fitness_values)
            mean = sum(fitness_values) / count
            variance = sum((value - mean) ** 2 for value in fitness_values) / count
            self._population_fitness.append(
                {
                    "iteration": int(iteration),
                    "count": count,
                    "mean": mean,
                    "std": variance**0.5,
                    "minimum": min(fitness_values),
                    "maximum": max(fitness_values),
                }
            )

        if self.config.agent_trajectory:
            if identity_error:
                return
            if self._trajectory_unavailable_reason is not None:
                return
            self._agent_trajectory.append(
                {
                    "iteration": int(iteration),
                    "agents": parsed,
                }
            )
            current_ids = set(ids)
            self._retired_agent_ids.update(self._active_agent_ids - current_ids)
            self._active_agent_ids = current_ids
            self._seen_agent_ids.update(ids)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached, JSON-serializable diagnostics payload."""
        trajectory_available = (
            self.config.agent_trajectory
            and self._trajectory_unavailable_reason is None
            and bool(self._agent_trajectory)
        )
        return {
            "optimization_diagnostics": {
                "schema_version": self.SCHEMA_VERSION,
                "minmax": self.minmax,
                "requested": {
                    "search_history": self.config.search_history,
                    "population_fitness": self.config.population_fitness,
                    "agent_trajectory": self.config.agent_trajectory,
                },
                "available": {
                    "search_history": self.config.search_history
                    and bool(self._search_history),
                    "population_fitness": self.config.population_fitness
                    and bool(self._population_fitness),
                    "agent_trajectory": trajectory_available,
                },
                "search_history": [deepcopy(item) for item in self._search_history],
                "population_fitness": [
                    deepcopy(item) for item in self._population_fitness
                ],
                "agent_trajectory": [
                    {
                        "iteration": item["iteration"],
                        "agents": [deepcopy(agent) for agent in item["agents"]],
                    }
                    for item in self._agent_trajectory
                ],
                "metadata": {
                    "counts": {
                        "evaluation_events_seen": self._evaluation_events_seen,
                        "search_history_records_stored": len(self._search_history),
                        "population_events_seen": self._population_events_seen,
                        "population_fitness_records_stored": len(
                            self._population_fitness
                        ),
                        "agent_trajectory_snapshots_stored": len(
                            self._agent_trajectory
                        ),
                        "distinct_agent_ids_seen": len(self._seen_agent_ids),
                    },
                    "sampling": {
                        "search_history_every": self.config.search_history_every,
                        "population_snapshot_every": self.config.population_snapshot_every,
                        "strategy": "deterministic_every_nth_event",
                    },
                    "truncated": {
                        "search_history": self._search_truncated,
                        "population": self._population_truncated,
                    },
                    "unavailable_reasons": {
                        "agent_trajectory": self._trajectory_unavailable_reason
                    } if self._trajectory_unavailable_reason else {},
                },
            }
        }



class MealpyDiagnosticAdapter:
    """Observe Mealpy lifecycle hooks and record population fitness summaries.

    The adapter wraps methods on one optimizer instance only. It never evaluates
    the objective function and never stores Mealpy's full population history.
    """

    def __init__(self, recorder: DiagnosticRecorder) -> None:
        if not isinstance(recorder, DiagnosticRecorder):
            raise TypeError("recorder must be a DiagnosticRecorder.")
        self.recorder = recorder
        self.recording_error: str | None = None
        self._attached = False

    def _capture_population(self, iteration: int, population: Any) -> None:
        if self.recording_error is not None:
            return
        try:
            agents = []
            for agent in population:
                target = getattr(agent, "target", None)
                if target is None or not hasattr(target, "fitness"):
                    raise ValueError(
                        "Mealpy agent does not expose target.fitness."
                    )
                # No position or synthetic identity is supplied: this adapter
                # supports population summaries, not agent trajectory identity.
                agents.append({"fitness": target.fitness})

            self.recorder.record_population(
                iteration=iteration,
                agents=agents,
            )
        except Exception as exc:
            self.recording_error = f"{type(exc).__name__}: {exc}"

    def attach(self, optimizer: Any) -> "MealpyDiagnosticAdapter":
        """Attach instance-local wrappers to Mealpy's lifecycle methods."""
        if self._attached:
            raise RuntimeError("Adapter is already attached.")
        original_after_initialization = getattr(
            optimizer, "after_initialization", None
        )
        original_track_optimize_step = getattr(
            optimizer, "track_optimize_step", None
        )
        if not callable(original_after_initialization) or not callable(
            original_track_optimize_step
        ):
            raise TypeError(
                "Optimizer must expose Mealpy after_initialization and "
                "track_optimize_step methods."
            )

        def after_initialization(instance):
            result = original_after_initialization()
            self._capture_population(0, getattr(instance, "pop", None))
            return result

        def track_optimize_step(instance, pop=None, epoch=None, runtime=None):
            result = original_track_optimize_step(pop, epoch, runtime)
            if epoch is None:
                self.recording_error = (
                    self.recording_error
                    or "Mealpy did not provide an iteration number."
                )
            else:
                self._capture_population(int(epoch), pop)
            return result

        optimizer.after_initialization = MethodType(
            after_initialization, optimizer
        )
        optimizer.track_optimize_step = MethodType(
            track_optimize_step, optimizer
        )
        self._attached = True
        return self
