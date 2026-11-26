
from agent.llm import MockLLM
from agent.memory_manager import MemoryManager
from agent.schemas import MemoryInference


import pytest


def test_facts_only_extraction_rejects_model_inferences():

    response = """
    {
      "schema_version": "1.0",
      "facts": [],
      "inferences": [
        {
          "id": "I1",
          "content": "用户偏好简短回答",
          "scope": "global",
          "status": "active",
          "evidence_ids": ["E1"]
        }
      ]
    }
    """

    llm = MockLLM([response])

    manager = MemoryManager(llm)

    with pytest.raises(
        ValueError,
        match="facts-only extraction mode"
    ):
        manager.extract_memory(
            history="E1: 用户要求报告控制在150字以内。",
            extract_inferences=False,
        )



def test_extract_and_correct_memory():

    extraction_response = """
    {
      "schema_version": "1.0",
      "facts": [
        {
          "id": "F1",
          "content": "某份报告要求控制在150字以内",
          "scope": "specific_report",
          "status": "active",
          "provenance": ["E1"]
        },
        {
          "id": "F2",
          "content": "用户要求代码解释逐步讲解",
          "scope": "code_explanation",
          "status": "active",
          "provenance": ["E2"]
        }
      ],
      "inferences": []
    }
    """

    correction_response = """
    {
      "state": {
        "schema_version": "1.0",
        "facts": [
          {
            "id": "F1",
            "content": "某份报告要求控制在150字以内",
            "scope": "specific_report",
            "status": "active",
            "provenance": ["E1"]
          },
          {
            "id": "F2",
            "content": "用户要求代码解释逐步讲解",
            "scope": "code_explanation",
            "status": "active",
            "provenance": ["E2"]
          }
        ],
        "inferences": [
          {
            "id": "I1",
            "content": "用户普遍偏好简短回答",
            "scope": "global",
            "status": "retracted",
            "evidence_ids": ["E1"]
          }
        ]
      },
      "operation_type": "update",
      "target_ids": ["I1"],
      "summary": "撤销错误的全局简短偏好推断",
      "evidence_ids": ["E1", "E2"]
    }
    """

    llm = MockLLM([
        extraction_response,
        correction_response,
    ])

    manager = MemoryManager(llm)

    history = """
    E1: 用户要求某份活动报告控制在150字以内。
    E2: 用户要求代码解释逐步讲解。
    """

    seed = [
        MemoryInference(
            id="I1",
            content="用户普遍偏好简短回答",
            scope="global",
            evidence_ids=["E1"],
        )
    ]

    # Step 1: Extract memory

    initial_state = manager.extract_memory(
        history,
        seed_inferences=seed,
    )

    assert len(initial_state.facts) == 2
    assert len(initial_state.inferences) == 1

    # Step 2: Apply correction

    corrected_state, operation = (
        manager.apply_correction(
            initial_state,
            correction="我没有普遍偏好简短回答。",
            evidence="E1, E2",
        )
    )

    # Step 3: Verify result

    assert corrected_state.facts == initial_state.facts

    assert (
        corrected_state.inferences[0].status
        == "retracted"
    )

    assert operation.operation_type == "update"

    assert operation.target_ids == ["I1"]

    assert len(llm.calls) == 2
