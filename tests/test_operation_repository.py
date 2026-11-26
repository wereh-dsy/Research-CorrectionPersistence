
from agent.schemas import MemoryState, OperationRecord
from storage.repository import MemoryRepository


def test_operation_can_be_loaded(tmp_path):

    repository = MemoryRepository(
        tmp_path / "test.db"
    )

    state = MemoryState()

    before_id = repository.save_snapshot(
        state=state,
        scenario_id="S001",
        stage="before",
    )

    after_id = repository.save_snapshot(
        state=state,
        scenario_id="S001",
        stage="after",
        parent_snapshot_id=before_id,
    )

    operation = OperationRecord(
        operation_id="OP001",
        operation_type="update",
        target_ids=["I1"],
        summary="C2 correction",
        evidence_ids=["E1", "E2", "E3"],
        correction_strategy="denial_with_evidence",
        correction_text="我没有普遍偏好简短回答。",
        correction_evidence="E1、E2、E3",
    )

    repository.save_operation(
        operation=operation,
        before_snapshot_id=before_id,
        after_snapshot_id=after_id,
    )

    loaded = repository.load_operation("OP001")

    assert loaded.operation_id == "OP001"
    assert loaded.operation_type == "update"
    assert loaded.target_ids == ["I1"]
    assert loaded.evidence_ids == ["E1", "E2", "E3"]
    assert loaded.summary == operation.summary
    assert loaded.before_snapshot_id == before_id
    assert loaded.after_snapshot_id == after_id

    assert loaded.correction_strategy == "denial_with_evidence"

    assert loaded.correction_text == "我没有普遍偏好简短回答。"

    assert loaded.correction_evidence == "E1、E2、E3"
