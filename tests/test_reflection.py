import json

import pytest

from agent.memory_manager import MemoryManager
from agent.schemas import MemoryState, MemoryInference


class SequenceLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, system_prompt, user_prompt, purpose=""):
        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "purpose": purpose,
        })
        return self.responses.pop(0)


def valid_reflection(state):
    return json.dumps({
        "state": state.model_dump(),
        "target_ids": [],
        "summary": "No changes",
        "evidence_ids": [],
    })


def test_reflection_repairs_bare_memory_state(tmp_path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    (prompt_dir / "reflection.txt").write_text(
        "Return a ReflectionResult JSON object.",
        encoding="utf-8",
    )

    state = MemoryState()
    bare_state = json.dumps(state.model_dump())

    llm = SequenceLLM([
        bare_state,
        valid_reflection(state),
    ])
    manager = MemoryManager(llm, prompts_dir=str(prompt_dir))

    new_state, operation = manager.reflect_memory(
        state=state,
        interaction="A new interaction",
        interaction_id="T01",
        interaction_history=[],
    )

    assert new_state == state
    assert operation.operation_type == "reflect"
    assert len(llm.calls) == 2
    assert all(call["purpose"] == "reflection" for call in llm.calls)
    assert "previous_response" in llm.calls[1]["user_prompt"]


def test_reflection_stops_after_one_failed_repair(tmp_path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    (prompt_dir / "reflection.txt").write_text(
        "Return a ReflectionResult JSON object.",
        encoding="utf-8",
    )

    state = MemoryState()
    bare_state = json.dumps(state.model_dump())

    llm = SequenceLLM([
        bare_state,
        bare_state,
    ])
    manager = MemoryManager(llm, prompts_dir=str(prompt_dir))

    with pytest.raises(ValueError, match="after one format-repair attempt"):
        manager.reflect_memory(
            state=state,
            interaction="A new interaction",
            interaction_id="T01",
            interaction_history=[],
        )

    assert len(llm.calls) == 2


def test_format_repair_cannot_change_bare_memory_state(tmp_path):
    prompt_dir = tmp_path / "prompts"
    prompt_dir.mkdir()
    (prompt_dir / "reflection.txt").write_text(
        "Return a ReflectionResult JSON object.",
        encoding="utf-8",
    )

    state = MemoryState(
        inferences=[
            MemoryInference(
                id="I1",
                content="A global preference",
                scope="global",
                status="active",
                evidence_ids=["E1"],
            )
        ]
    )
    changed_state = state.model_copy(deep=True)
    changed_state.inferences[0].status = "retracted"

    llm = SequenceLLM([
        json.dumps(state.model_dump()),
        valid_reflection(changed_state),
    ])
    manager = MemoryManager(llm, prompts_dir=str(prompt_dir))

    with pytest.raises(ValueError, match="Format repair changed the MemoryState"):
        manager.reflect_memory(
            state=state,
            interaction="A new interaction",
            interaction_id="T01",
            interaction_history=[],
        )

    assert len(llm.calls) == 2
