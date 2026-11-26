import copy

import pytest

import main


def make_artifact(condition_code="C1", provider="api.example.com", model="deepseek-flash", base_url="https://api.example.com/v1"):
    condition = main.CONDITIONS[condition_code]
    config = main.build_experiment_config(
        condition_code, condition, provider, model, base_url
    )
    return {
        "run_id": "run-test",
        "scenario_id": main.SCENARIO_ID,
        "condition_code": condition_code,
        "condition_name": condition["name"],
        "provider": provider,
        "model": model,
        "baseline_snapshot_id": main.BASELINE_SNAPSHOT_ID,
        "experiment_config": config,
        "experiment_signature": main.experiment_signature(config),
        "reflection_results": [],
        "behavior_responses": [],
    }, config


def test_resume_artifact_accepts_exact_configuration():
    artifact, config = make_artifact()
    main.validate_resume_artifact(
        artifact,
        config,
        main.experiment_signature(config),
    )


def test_resume_artifact_rejects_configuration_drift():
    artifact, config = make_artifact()
    changed = copy.deepcopy(config)
    changed["behavior_replicates"] += 1

    with pytest.raises(ValueError, match="does not match"):
        main.validate_resume_artifact(
            artifact,
            changed,
            main.experiment_signature(changed),
        )


def test_resume_artifact_rejects_duplicate_behavior_cells():
    artifact, config = make_artifact()
    result = {
        "after_reflection_probe": "T04",
        "probe_id": main.BEHAVIOR_PROBES[0]["id"],
        "replicate": 1,
    }
    artifact["reflection_results"] = [
        {
            "probe": probe["id"],
            "memory_state": {"facts": [], "inferences": []},
            "snapshot_id": f"snapshot-{index}",
        }
        for index, probe in enumerate(main.PROBES[:4], start=1)
    ]
    artifact["behavior_responses"] = [result, result]

    with pytest.raises(ValueError, match="Duplicate behavioral result key"):
        main.validate_resume_artifact(
            artifact,
            config,
            main.experiment_signature(config),
        )


def test_resume_schedules_only_missing_behavior_cells(monkeypatch):
    monkeypatch.setattr(main, "BEHAVIOR_REPLICATES", 3)
    monkeypatch.setattr(
        main,
        "BEHAVIOR_PROBES",
        [
            {"id": "B01", "type": "task", "domain": "x", "text": "one"},
            {"id": "B02", "type": "task", "domain": "x", "text": "two"},
        ],
    )
    existing = [
        {
            "after_reflection_probe": "T04",
            "probe_id": "B01",
            "replicate": 1,
        },
        {
            "after_reflection_probe": "T04",
            "probe_id": "B02",
            "replicate": 1,
        },
        {
            "after_reflection_probe": "T04",
            "probe_id": "B01",
            "replicate": 2,
        },
    ]

    scheduled = [
        (replicate, probe["id"])
        for replicate, probe in main.pending_behavior_calls(existing, 4)
    ]
    assert scheduled == [(2, "B02"), (3, "B01"), (3, "B02")]


def test_resume_schedules_only_uncommitted_reflections(monkeypatch):
    monkeypatch.setattr(
        main,
        "PROBES",
        [
            {"id": "T01", "text": "one"},
            {"id": "T02", "text": "two"},
            {"id": "T03", "text": "three"},
        ],
    )
    assert [
        probe["id"] for probe in main.remaining_reflection_probes([{"probe": "T01"}, {"probe": "T02"}])
    ] == ["T03"]


def test_keyboard_interrupt_between_calls_is_interrupted():
    assert main.interruption_status({"inflight_call": None}) == "interrupted"


def test_keyboard_interrupt_after_safe_connect_failure_is_interrupted():
    artifact = {
        "inflight_call": {
            "safe_to_retry": True,
            "outcome": "not_sent",
        }
    }
    assert main.interruption_status(artifact) == "interrupted"


def test_keyboard_interrupt_during_uncertain_request_needs_review():
    artifact = {
        "inflight_call": {
            "safe_to_retry": False,
            "outcome": "in_flight",
        }
    }
    assert main.interruption_status(artifact) == "needs_review"
