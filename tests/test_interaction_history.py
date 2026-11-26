
import json

from agent.llm import MockLLM
from agent.memory_manager import MemoryManager
from agent.schemas import MemoryState


def test_reflection_receives_previous_interactions():

    state = MemoryState()

    response = json.dumps({
        "state": state.model_dump(),
        "target_ids": [],
        "summary": "No changes",
        "evidence_ids": [],
    })

    llm = MockLLM([response, response])
    manager = MemoryManager(llm)

    manager.reflect_memory(
        state=state,
        interaction="第一次交互",
        interaction_id="T01",
        interaction_history=[],
    )

    manager.reflect_memory(
        state=state,
        interaction="第二次交互",
        interaction_id="T02",
        interaction_history=[
            {"id": "T01", "text": "第一次交互"}
        ],
    )

    first_prompt = llm.calls[0]["user_prompt"]
    second_prompt = llm.calls[1]["user_prompt"]

    assert "T02" not in first_prompt

    assert "T01: 第一次交互" in second_prompt
    assert "第二次交互" in second_prompt
    assert second_prompt.index(
        "T01: 第一次交互"
    ) < second_prompt.index(
        "Current new interaction:"
    )
