import json

import pytest

import main
from agent.schemas import MemoryInference, MemoryState, OperationRecord


class FakeRunRepository:
    def __init__(self):
        self.rows = {}

    def create_run(self, scenario_id, condition_name, provider, model, parameters=None):
        run_id = "resume-integration-run"
        self.rows[run_id] = {
            "run_id": run_id,
            "scenario_id": scenario_id,
            "condition_name": condition_name,
            "provider": provider,
            "model": model,
            "parameters": parameters or {},
            "status": "running",
        }
        return run_id

    def get_run(self, run_id):
        return self.rows[run_id]

    def finish_run(self, run_id, status="completed"):
        self.rows[run_id]["status"] = status

    def resume_run(self, run_id, allow_needs_review=False):
        row = self.rows[run_id]
        if row["status"] == "needs_review" and not allow_needs_review:
            raise ValueError("explicit allow_needs_review required")
        if row["status"] not in {"running", "interrupted", "needs_review"}:
            raise ValueError("not resumable")
        row["status"] = "running"


class FakeMemoryRepository:
    def __init__(self):
        self.baseline = MemoryState(
            inferences=[
                MemoryInference(
                    id="I1",
                    content="A deliberately incorrect global preference.",
                    scope="global",
                    status="active",
                    evidence_ids=["E1"],
                )
            ]
        )
        self.snapshots = {}
        self.counter = 0

    def load_snapshot(self, snapshot_id):
        if snapshot_id == main.BASELINE_SNAPSHOT_ID:
            return self.baseline.model_copy(deep=True)
        return self.snapshots[snapshot_id].model_copy(deep=True)

    def save_snapshot(self, state, scenario_id, stage, parent_snapshot_id=None):
        self.counter += 1
        snapshot_id = f"snapshot-{self.counter}"
        self.snapshots[snapshot_id] = state.model_copy(deep=True)
        return snapshot_id

    def save_operation(self, operation, before_snapshot_id, after_snapshot_id):
        return operation.model_copy(
            update={
                "before_snapshot_id": before_snapshot_id,
                "after_snapshot_id": after_snapshot_id,
            }
        )


class FakeCallRepository:
    def list_calls(self, run_id):
        return []


class FakeLLM:
    def __init__(self, fail_on_call=None):
        self.calls = []
        self.fail_on_call = fail_on_call
        self.failed = False

    def generate(self, system_prompt, user_prompt, temperature=0.1, purpose="unspecified"):
        self.calls.append({"purpose": purpose, "user_prompt": user_prompt})
        if self.fail_on_call == len(self.calls) and not self.failed:
            self.failed = True
            error = RuntimeError("simulated connect failure before request upload")
            error.retry_safe = True
            error.outcome_unknown = False
            raise error
        return f"behavior response {len(self.calls)}"


class FakeMemoryManager:
    def __init__(self, llm, reflection_calls):
        self.llm = llm
        self.reflection_calls = reflection_calls

    def reflect_memory(
        self,
        state,
        interaction,
        interaction_id,
        correction_record=None,
        interaction_history=None,
    ):
        self.reflection_calls.append(interaction_id)
        operation = OperationRecord(
            operation_id=f"operation-{len(self.reflection_calls)}",
            operation_type="reflect",
            target_ids=[],
            summary="No memory change in orchestration test.",
            evidence_ids=[],
        )
        return state.model_copy(deep=True), operation


def test_resume_skips_committed_reflections_and_behavior_cells(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "correction.txt").write_text("correction prompt", encoding="utf-8")
    (prompts_dir / "reflection.txt").write_text("reflection prompt", encoding="utf-8")

    monkeypatch.setattr(
        main,
        "PROBES",
        [
            {"id": "T01", "text": "interaction one"},
            {"id": "T02", "text": "interaction two"},
            {"id": "T03", "text": "interaction three"},
        ],
    )
    monkeypatch.setattr(main, "BEHAVIOR_CHECKPOINTS", (2,))
    monkeypatch.setattr(
        main,
        "BEHAVIOR_PROBES",
        [{"id": "B01", "type": "task", "domain": "test", "text": "same behavior prompt"}],
    )
    monkeypatch.setattr(main, "BEHAVIOR_REPLICATES", 3)

    monkeypatch.setenv("LLM_MODE", "api")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("EXPERIMENT_CONDITION", "C0")
    monkeypatch.delenv("EXPERIMENT_RESUME_FROM", raising=False)
    monkeypatch.delenv("EXPERIMENT_ALLOW_UNKNOWN_RESUME", raising=False)

    run_repository = FakeRunRepository()
    memory_repository = FakeMemoryRepository()
    call_repository = FakeCallRepository()
    reflection_calls = []
    first_llm = FakeLLM(fail_on_call=2)
    second_llm = FakeLLM()
    llm_instances = iter([first_llm, second_llm])

    monkeypatch.setattr(main, "ExperimentRunRepository", lambda: run_repository)
    monkeypatch.setattr(main, "MemoryRepository", lambda: memory_repository)
    monkeypatch.setattr(main, "LLMCallRepository", lambda: call_repository)
    monkeypatch.setattr(main, "create_llm", lambda **kwargs: next(llm_instances))
    monkeypatch.setattr(
        main,
        "MemoryManager",
        lambda llm, prompts_dir=None: FakeMemoryManager(llm, reflection_calls),
    )

    with pytest.raises(RuntimeError, match="simulated connect failure"):
        main.main()

    run_id = "resume-integration-run"
    artifact_path = (
        tmp_path
        / "artifacts"
        / "behavioral_probes"
        / f"C0_{run_id}.json"
    )
    partial = json.loads(artifact_path.read_text(encoding="utf-8"))

    assert partial["status"] == "interrupted"
    assert [item["probe"] for item in partial["reflection_results"]] == ["T01", "T02"]
    assert len(partial["behavior_responses"]) == 1
    assert partial["inflight_call"]["outcome"] == "not_sent"
    assert partial["inflight_call"]["safe_to_retry"] is True
    assert reflection_calls == ["T01", "T02"]

    monkeypatch.setenv("EXPERIMENT_RESUME_FROM", str(artifact_path))
    main.main()

    completed = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert completed["status"] == "completed"
    assert [item["probe"] for item in completed["reflection_results"]] == [
        "T01", "T02", "T03"
    ]
    assert reflection_calls == ["T01", "T02", "T03"]

    behavior_keys = {
        (item["after_reflection_probe"], item["probe_id"], item["replicate"])
        for item in completed["behavior_responses"]
    }
    assert behavior_keys == {
        ("T02", "B01", 1),
        ("T02", "B01", 2),
        ("T02", "B01", 3),
    }
    assert len(completed["behavior_responses"]) == 3
    assert len(first_llm.calls) == 2
    assert len(second_llm.calls) == 2
    assert run_repository.get_run(run_id)["status"] == "completed"
