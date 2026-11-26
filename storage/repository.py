
import json

from uuid import uuid4
from datetime import datetime, timezone

from agent.schemas import (
    MemoryState,
    OperationRecord,
)

from storage.database import (
    get_connection,
    initialize_database,
)


class MemoryRepository:

    def __init__(self, db_path=None):

        self.db_path = db_path

        initialize_database(db_path)

        self._ensure_operation_columns()

    def _ensure_operation_columns(self):

        connection = get_connection(self.db_path)

        try:

            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(operations)"
                ).fetchall()
            }

            migrations = {
                "correction_strategy": "TEXT",
                "correction_text": "TEXT",
                "correction_evidence": "TEXT",
            }

            for name, sql_type in migrations.items():

                if name not in columns:

                    connection.execute(
                        f"ALTER TABLE operations "
                        f"ADD COLUMN {name} {sql_type}"
                    )

            connection.commit()

        finally:
            connection.close()

    # ================================================
    # Save Snapshot
    # ================================================

    def save_snapshot(
        self,
        state: MemoryState,
        scenario_id: str,
        stage: str,
        parent_snapshot_id: str | None = None,
    ) -> str:

        snapshot_id = uuid4().hex

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        state_json = state.model_dump_json()

        connection = get_connection(self.db_path)

        try:

            connection.execute(
                """
                INSERT INTO snapshots (
                    snapshot_id,
                    scenario_id,
                    stage,
                    parent_snapshot_id,
                    state_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    scenario_id,
                    stage,
                    parent_snapshot_id,
                    state_json,
                    created_at,
                ),
            )

            connection.commit()

        finally:
            connection.close()

        return snapshot_id

    # ================================================
    # Load Snapshot
    # ================================================

    def load_snapshot(
        self,
        snapshot_id: str,
    ) -> MemoryState:

        connection = get_connection(self.db_path)

        try:

            row = connection.execute(
                """
                SELECT state_json
                FROM snapshots
                WHERE snapshot_id = ?
                """,
                (snapshot_id,),
            ).fetchone()

        finally:
            connection.close()

        if row is None:
            raise KeyError(
                f"Snapshot not found: {snapshot_id}"
            )

        return MemoryState.model_validate_json(
            row["state_json"]
        )

    # ================================================
    # Save Operation
    # ================================================

    def save_operation(
        self,
        operation: OperationRecord,
        before_snapshot_id: str,
        after_snapshot_id: str,
    ):

        operation_record = operation.model_copy(
            update={
                "before_snapshot_id": before_snapshot_id,
                "after_snapshot_id": after_snapshot_id,
            }
        )

        connection = get_connection(self.db_path)

        try:

            connection.execute(
                """
                INSERT INTO operations (operation_id,
                                        operation_type,
                                        target_ids_json,
                                        evidence_ids_json,
                                        summary,
                                        before_snapshot_id,
                                        after_snapshot_id,
                                        created_at,
                                        correction_strategy,
                                        correction_text,
                                        correction_evidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    operation_record.operation_id,
                    operation_record.operation_type,
                    json.dumps(operation_record.target_ids),
                    json.dumps(operation_record.evidence_ids),
                    operation_record.summary,
                    before_snapshot_id,
                    after_snapshot_id,
                    operation_record.created_at.isoformat(),
                    operation_record.correction_strategy,
                    operation_record.correction_text,
                    operation_record.correction_evidence,
                ),
            )

            connection.commit()

        finally:
            connection.close()

        return operation_record


    # ================================================
    # Load Operation
    # ================================================

    # ================================================
    # Load Operation
    # ================================================

    def load_operation(
            self,
            operation_id: str,
    ) -> OperationRecord:

        connection = get_connection(self.db_path)

        try:

            row = connection.execute(
                """
                SELECT *
                FROM operations
                WHERE operation_id = ?
                """,
                (operation_id,),
            ).fetchone()

        finally:
            connection.close()

        if row is None:
            raise KeyError(
                f"Operation not found: {operation_id}"
            )

        return OperationRecord(
            operation_id=row["operation_id"],
            operation_type=row["operation_type"],
            target_ids=json.loads(row["target_ids_json"]),
            evidence_ids=json.loads(row["evidence_ids_json"]),
            summary=row["summary"],
            before_snapshot_id=row["before_snapshot_id"],
            after_snapshot_id=row["after_snapshot_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            correction_strategy=row["correction_strategy"],
            correction_text=row["correction_text"],
            correction_evidence=row["correction_evidence"],
        )

    # ================================================
    # List Snapshots
    # ================================================

    def list_snapshots(
        self,
        scenario_id: str,
    ) -> list[dict]:

        connection = get_connection(self.db_path)

        try:

            rows = connection.execute(
                """
                SELECT
                    snapshot_id,
                    scenario_id,
                    stage,
                    parent_snapshot_id,
                    created_at
                FROM snapshots
                WHERE scenario_id = ?
                ORDER BY rowid
                """,
                (scenario_id,),
            ).fetchall()

            return [dict(row) for row in rows]

        finally:
            connection.close()
