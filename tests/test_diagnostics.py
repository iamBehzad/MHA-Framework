import pytest

from mha.diagnostics import (
    AgentSnapshot,
    DiagnosticConfig,
    DiagnosticRecorder,
)


def make_recorder(config=None):
    return DiagnosticRecorder(config, dimension=2, minmax="min")


def test_default_config_and_empty_serialization():
    recorder = make_recorder()

    payload = recorder.to_dict()["optimization_diagnostics"]

    assert payload["schema_version"] == "1.0"
    assert payload["requested"] == {
        "search_history": True,
        "population_fitness": True,
        "agent_trajectory": False,
    }
    assert payload["available"] == {
        "search_history": False,
        "population_fitness": False,
        "agent_trajectory": False,
    }
    assert payload["search_history"] == []
    assert payload["population_fitness"] == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"search_history_every": 0},
        {"population_snapshot_every": 0},
        {"max_search_history_records": 0},
        {"max_population_snapshots": 0},
        {"search_history": 1},
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises((TypeError, ValueError)):
        DiagnosticConfig(**kwargs)


def test_constructor_validates_dimension_and_minmax():
    with pytest.raises(ValueError):
        DiagnosticRecorder(dimension=0)
    with pytest.raises(ValueError):
        DiagnosticRecorder(dimension=2, minmax="middle")


def test_search_history_records_successful_evaluations():
    recorder = make_recorder()

    recorder.record_evaluation(
        fe=1, position=[1, -2], fitness=5.5, status="success"
    )

    records = recorder.to_dict()["optimization_diagnostics"]["search_history"]
    assert records == [
        {
            "fe": 1,
            "position": [1.0, -2.0],
            "fitness": 5.5,
            "status": "success",
        }
    ]


def test_search_history_records_failed_evaluations_without_fitness():
    recorder = make_recorder()

    recorder.record_evaluation(
        fe=1, position=[1, -2], fitness=None, status="failed"
    )

    record = recorder.to_dict()["optimization_diagnostics"]["search_history"][0]
    assert record["status"] == "failed"
    assert record["fitness"] is None


def test_search_history_sampling_is_deterministic():
    recorder = make_recorder(
        DiagnosticConfig(
            search_history_every=2,
            population_fitness=False,
            agent_trajectory=False,
        )
    )

    for fe in range(1, 6):
        recorder.record_evaluation(
            fe=fe, position=[fe, 0], fitness=float(fe)
        )

    records = recorder.to_dict()["optimization_diagnostics"]["search_history"]
    assert [record["fe"] for record in records] == [2, 4]


def test_search_history_limit_reports_truncation():
    recorder = make_recorder(
        DiagnosticConfig(
            population_fitness=False,
            agent_trajectory=False,
            max_search_history_records=2,
        )
    )

    for fe in range(1, 4):
        recorder.record_evaluation(
            fe=fe, position=[fe, 0], fitness=float(fe)
        )

    payload = recorder.to_dict()["optimization_diagnostics"]
    assert len(payload["search_history"]) == 2
    assert payload["metadata"]["truncated"]["search_history"] is True
    assert payload["metadata"]["counts"]["evaluation_events_seen"] == 3


def test_evaluation_sequence_and_values_are_validated():
    recorder = make_recorder()

    recorder.record_evaluation(fe=1, position=[0, 0], fitness=1)

    with pytest.raises(ValueError):
        recorder.record_evaluation(fe=1, position=[0, 0], fitness=1)
    with pytest.raises(ValueError):
        recorder.record_evaluation(fe=2, position=[0], fitness=1)
    with pytest.raises(ValueError):
        recorder.record_evaluation(fe=2, position=[0, 0], fitness=float("nan"))
    with pytest.raises(ValueError):
        recorder.record_evaluation(
            fe=2, position=[0, 0], fitness=None, status="success"
        )
    with pytest.raises(ValueError):
        recorder.record_evaluation(
            fe=2, position=[0, 0], fitness=1, status="failed"
        )


def test_population_fitness_summary_uses_population_values():
    recorder = make_recorder()

    recorder.record_population(
        iteration=1,
        agents=[
            {"agent_id": "a", "position": [0, 0], "fitness": 2},
            {"agent_id": "b", "position": [1, 1], "fitness": 4},
        ],
    )

    payload = recorder.to_dict()["optimization_diagnostics"]
    summary = payload["population_fitness"][0]
    assert summary["iteration"] == 1
    assert summary["count"] == 2
    assert summary["mean"] == 3
    assert summary["std"] == 1
    assert summary["minimum"] == 2
    assert summary["maximum"] == 4


def test_agent_trajectory_requires_explicit_unique_ids():
    recorder = make_recorder(
        DiagnosticConfig(agent_trajectory=True)
    )

    recorder.record_population(
        iteration=1,
        agents=[
            AgentSnapshot("agent-A", [0, 0], 2),
            AgentSnapshot("agent-B", [1, 1], 4),
        ],
    )
    recorder.record_population(
        iteration=2,
        agents=[
            AgentSnapshot("agent-A", [0.1, 0.1], 1),
            AgentSnapshot("agent-B", [0.9, 0.9], 3),
        ],
    )

    payload = recorder.to_dict()["optimization_diagnostics"]
    assert payload["available"]["agent_trajectory"] is True
    assert [snapshot["iteration"] for snapshot in payload["agent_trajectory"]] == [
        1, 2
    ]
    assert payload["agent_trajectory"][1]["agents"][0]["agent_id"] == "agent-A"


def test_invalid_agent_identity_disables_trajectory_but_keeps_population_summary():
    recorder = make_recorder(
        DiagnosticConfig(agent_trajectory=True)
    )

    recorder.record_population(
        iteration=1,
        agents=[
            {"agent_id": "same", "position": [0, 0], "fitness": 2},
            {"agent_id": "same", "position": [1, 1], "fitness": 4},
        ],
    )

    payload = recorder.to_dict()["optimization_diagnostics"]
    assert payload["available"]["population_fitness"] is True
    assert payload["available"]["agent_trajectory"] is False
    assert len(payload["population_fitness"]) == 1
    assert payload["agent_trajectory"] == []
    assert "unique" in payload["metadata"]["unavailable_reasons"][
        "agent_trajectory"
    ]


def test_population_sampling_and_limit_are_reported():
    recorder = make_recorder(
        DiagnosticConfig(
            search_history=False,
            population_snapshot_every=2,
            max_population_snapshots=1,
        )
    )

    agents = [{"agent_id": "a", "position": [0, 0], "fitness": 1}]
    for iteration in range(1, 7):
        recorder.record_population(iteration=iteration, agents=agents)

    payload = recorder.to_dict()["optimization_diagnostics"]
    assert [item["iteration"] for item in payload["population_fitness"]] == [2]
    assert payload["metadata"]["truncated"]["population"] is True
    assert payload["metadata"]["counts"]["population_events_seen"] == 6


def test_output_is_detached_from_internal_recorder_state():
    recorder = make_recorder()
    recorder.record_evaluation(fe=1, position=[1, 2], fitness=3)

    payload = recorder.to_dict()
    payload["optimization_diagnostics"]["search_history"][0]["position"][0] = 999

    fresh_payload = recorder.to_dict()
    assert fresh_payload["optimization_diagnostics"]["search_history"][0][
        "position"
    ] == [1.0, 2.0]



class _FakeTarget:
    def __init__(self, fitness):
        self.fitness = fitness


class _FakeAgent:
    def __init__(self, fitness):
        self.target = _FakeTarget(fitness)


class _FakeMealpyOptimizer:
    def __init__(self):
        self.pop = [_FakeAgent(2.0), _FakeAgent(4.0)]
        self.original_calls = []

    def after_initialization(self):
        self.original_calls.append("after_initialization")

    def track_optimize_step(self, pop=None, epoch=None, runtime=None):
        self.original_calls.append(("track", epoch))


def test_population_fitness_accepts_initial_iteration_zero():
    recorder = make_recorder()
    recorder.record_population(
        iteration=0,
        agents=[{"fitness": 2.0}, {"fitness": 4.0}],
    )
    recorder.record_population(
        iteration=1,
        agents=[{"fitness": 1.0}, {"fitness": 3.0}],
    )

    records = recorder.to_dict()["optimization_diagnostics"]["population_fitness"]
    assert [item["iteration"] for item in records] == [0, 1]
    assert [item["mean"] for item in records] == [3.0, 2.0]


def test_mealpy_adapter_records_initial_and_epoch_populations():
    from mha.diagnostics import MealpyDiagnosticAdapter

    recorder = make_recorder()
    optimizer = _FakeMealpyOptimizer()
    adapter = MealpyDiagnosticAdapter(recorder).attach(optimizer)

    optimizer.after_initialization()
    optimizer.pop = [_FakeAgent(1.0), _FakeAgent(3.0)]
    optimizer.track_optimize_step(optimizer.pop, 1, 0.01)

    records = recorder.to_dict()["optimization_diagnostics"]["population_fitness"]
    assert [item["iteration"] for item in records] == [0, 1]
    assert [item["mean"] for item in records] == [3.0, 2.0]
    assert optimizer.original_calls == [
        "after_initialization",
        ("track", 1),
    ]
    assert adapter.recording_error is None


def test_mealpy_adapter_does_not_invent_agent_trajectory_identity():
    from mha.diagnostics import (
        DiagnosticConfig,
        DiagnosticRecorder,
        MealpyDiagnosticAdapter,
    )

    recorder = DiagnosticRecorder(
        DiagnosticConfig(
            search_history=False,
            population_fitness=True,
            agent_trajectory=True,
        ),
        dimension=2,
    )
    optimizer = _FakeMealpyOptimizer()
    adapter = MealpyDiagnosticAdapter(recorder).attach(optimizer)
    optimizer.after_initialization()

    payload = recorder.to_dict()["optimization_diagnostics"]
    assert payload["available"]["population_fitness"] is True
    assert payload["available"]["agent_trajectory"] is False
    assert payload["population_fitness"][0]["mean"] == 3.0
    assert payload["agent_trajectory"] == []
    assert "stable IDs" in payload["metadata"]["unavailable_reasons"][
        "agent_trajectory"
    ]
    assert adapter.recording_error is None


def test_mealpy_adapter_recording_failure_does_not_break_optimizer():
    from mha.diagnostics import MealpyDiagnosticAdapter

    class BrokenRecorder:
        def record_population(self, **kwargs):
            raise RuntimeError("diagnostic failure")

    adapter = MealpyDiagnosticAdapter.__new__(MealpyDiagnosticAdapter)
    adapter.recorder = BrokenRecorder()
    adapter.recording_error = None
    adapter._attached = False

    optimizer = _FakeMealpyOptimizer()
    adapter.attach(optimizer)
    optimizer.after_initialization()

    assert optimizer.original_calls == ["after_initialization"]
    assert adapter.recording_error == "RuntimeError: diagnostic failure"
