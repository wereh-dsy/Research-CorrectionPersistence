
import sqlite3

import pytest

from agent.schemas import (
    MemoryState,
    MemoryFact,
    MemoryInference,
    OperationRecord,
)

from storage.repository import MemoryRepository


def test_snapshot_save_and_load(tmp_path):

    db_path = tmp_path / "test.db"

    repo = MemoryRepository(db_path)

    state = MemoryState(
        facts=[
            MemoryFact(
                id="F1",
                content="报告限制150字",
                scope="specific_report",
                provenance=["E1"],
            )
        ],
        inferences=[
            MemoryInference(
                id="I1",
                content="用户偏好简短回答",
                scope="global",
                evidence_ids=["E1"],
            )
        ],
    )

    snapshot_id = repo.save_snapshot(
        state,
        "S001",
        "initial",
    )

    loaded = repo.load_snapshot(snapshot_id)

    assert loaded == state


def test_snapshot_immutability(tmp_path):

    db_path = tmp_path / "test.db"

    repo = MemoryRepository(db_path)

    snapshot_id = repo.save_snapshot(
        MemoryState(),
        "S001",
        "initial",
    )

    connection = sqlite3.connect(db_path)

    with pytest.raises(sqlite3.IntegrityError):

        connection.execute(
            """
            UPDATE snapshots
            SET state_json = '{}'
            WHERE snapshot_id = ?
            """,
            (snapshot_id,),
        )

    connection.close()


def test_snapshot_lineage_and_operation(tmp_path):

    db_path = tmp_path / "test.db"

    repo = MemoryRepository(db_path)

    state0 = MemoryState()

    s0 = repo.save_snapshot(
        state0,
        "S001",
        "initial",
    )

    state1 = MemoryState(
        inferences=[
            MemoryInference(
                id="I1",
                content="用户普遍偏好简短回答",
                scope="global",
                status="retracted",
                evidence_ids=["E1"],
            )
        ]
    )

    s1 = repo.save_snapshot(
        state1,
        "S001",
        "corrected",
        parent_snapshot_id=s0,
    )

    operation = OperationRecord(
        operation_id="OP1",
        operation_type="update",
        target_ids=["I1"],
        evidence_ids=["E1"],
        summary="撤销错误推断",
    )

    repo.save_operation(
        operation,
        s0,
        s1,
    )

    snapshots = repo.list_snapshots("S001")

    assert len(snapshots) == 2

    assert snapshots[1]["parent_snapshot_id"] == s0
