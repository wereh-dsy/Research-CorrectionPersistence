import json

from uuid import uuid4
from datetime import datetime, timezone

from storage.database import (
    get_connection,
    initialize_database,
)


class ExperimentRunRepository:

    VALID_STATUSES = {
        "running",
        "completed",
        "failed",
        "interrupted",
        "needs_review",
    }

    RESUMABLE_STATUSES = {
        "running",
        "interrupted",
    }

    def __init__(self, db_path=None):
        self.db_path = db_path
        initialize_database(db_path)

    # =============================================
    # Create Run
    # =============================================

    def create_run(
        self,
        scenario_id: str,
        condition_name: str,
        provider: str,
        model: str,
        parameters: dict | None = None,
    ) -> str:

        run_id = uuid4().hex
        started_at = datetime.now(timezone.utc).isoformat()
        connection = get_connection(self.db_path)

        try:
            connection.execute(
                """
                INSERT INTO experiment_runs (
                    run_id,
                    scenario_id,
                    condition_name,
                    provider,
                    model,
                    parameters_json,
                    started_at,
                    finished_at,
                    status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    run_id,
                    scenario_id,
                    condition_name,
                    provider,
                    model,
                    json.dumps(parameters or {}, ensure_ascii=False),
                    started_at,
                    "running",
                ),
            )
            connection.commit()
        finally:
            connection.close()

        return run_id

    # =============================================
    # Finish Run
    # =============================================

    def finish_run(
        self,
        run_id: str,
        status: str = "completed",
    ):

        if status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid run status: {status}")

        if status == "running":
            raise ValueError("finish_run cannot set status to running.")

        finished_at = datetime.now(timezone.utc).isoformat()
        connection = get_connection(self.db_path)

        try:
            cursor = connection.execute(
                """
                UPDATE experiment_runs
                SET status = ?, finished_at = ?
                WHERE run_id = ?
                AND status = 'running'
                """,
                (status, finished_at, run_id),
            )

            if cursor.rowcount != 1:
                raise ValueError(
                    f"Run not found or already finished: {run_id}"
                )

            connection.commit()
        finally:
            connection.close()

    # =============================================
    # Resume Run
    # =============================================

    def resume_run(
        self,
        run_id: str,
        allow_needs_review: bool = False,
    ):
        """Reopen an interrupted run.

        `needs_review` is deliberately not resumable unless the caller
        explicitly confirms that replaying an uncertain request is acceptable.
        """

        run = self.get_run(run_id)
        current_status = run["status"]

        if current_status == "running":
            return

        if current_status == "needs_review":
            if not allow_needs_review:
                raise ValueError(
                    "Run needs review; explicit allow_needs_review=True is required."
                )
        elif current_status not in self.RESUMABLE_STATUSES:
            raise ValueError(
                f"Run cannot be resumed from status: {current_status}"
            )

        connection = get_connection(self.db_path)
        try:
            cursor = connection.execute(
                """
                UPDATE experiment_runs
                SET status = 'running', finished_at = NULL
                WHERE run_id = ? AND status = ?
                """,
                (run_id, current_status),
            )
            if cursor.rowcount != 1:
                raise ValueError(
                    f"Run status changed while resuming: {run_id}"
                )
            connection.commit()
        finally:
            connection.close()

    # =============================================
    # Get Run
    # =============================================

    def get_run(self, run_id: str) -> dict:

        connection = get_connection(self.db_path)
        try:
            row = connection.execute(
                """
                SELECT *
                FROM experiment_runs
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        finally:
            connection.close()

        if row is None:
            raise KeyError(f"Run not found: {run_id}")

        result = dict(row)
        result["parameters"] = json.loads(
            result.pop("parameters_json")
        )
        return result

    # =============================================
    # List Runs
    # =============================================

    def list_runs(self, scenario_id: str) -> list[dict]:

        connection = get_connection(self.db_path)
        try:
            rows = connection.execute(
                """
                SELECT *
                FROM experiment_runs
                WHERE scenario_id = ?
                ORDER BY started_at
                """,
                (scenario_id,),
            ).fetchall()

            results = []
            for row in rows:
                item = dict(row)
                item["parameters"] = json.loads(
                    item.pop("parameters_json")
                )
                results.append(item)
            return results
        finally:
            connection.close()
