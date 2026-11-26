
from uuid import uuid4
from datetime import datetime, timezone

from storage.database import (
    get_connection,
    initialize_database,
)


class LLMCallRepository:

    def __init__(self, db_path=None):

        self.db_path = db_path

        initialize_database(db_path)

    # =============================================
    # Save LLM Call
    # =============================================

    def save_call(self, record: dict) -> str:

        call_id = record.get("call_id") or uuid4().hex

        created_at = record.get("created_at") or (
            datetime.now(timezone.utc).isoformat()
        )

        connection = get_connection(self.db_path)

        try:

            connection.execute(
                """
                INSERT INTO llm_calls (
                    call_id,
                    run_id,
                    purpose,
                    provider,
                    model,
                    temperature,
                    max_tokens,
                    system_prompt,
                    user_prompt,
                    raw_response,
                    input_tokens,
                    output_tokens,
                    latency_ms,
                    created_at,
                    error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call_id,
                    record["run_id"],
                    record["purpose"],
                    record["provider"],
                    record["model"],
                    record.get("temperature"),
                    record.get("max_tokens"),
                    record["system_prompt"],
                    record["user_prompt"],
                    record.get("raw_response"),
                    record.get("input_tokens"),
                    record.get("output_tokens"),
                    record.get("latency_ms"),
                    created_at,
                    record.get("error"),
                ),
            )

            connection.commit()

        finally:
            connection.close()

        return call_id

    # =============================================
    # List Calls
    # =============================================

    def list_calls(self, run_id: str) -> list[dict]:

        connection = get_connection(self.db_path)

        try:

            rows = connection.execute(
                """
                SELECT *
                FROM llm_calls
                WHERE run_id = ?
                ORDER BY created_at, rowid
                """,
                (run_id,),
            ).fetchall()

            return [dict(row) for row in rows]

        finally:
            connection.close()

    # =============================================
    # Get Single Call
    # =============================================

    def get_call(self, call_id: str) -> dict:

        connection = get_connection(self.db_path)

        try:

            row = connection.execute(
                """
                SELECT *
                FROM llm_calls
                WHERE call_id = ?
                """,
                (call_id,),
            ).fetchone()

        finally:
            connection.close()

        if row is None:
            raise KeyError(
                f"LLM call not found: {call_id}"
            )

        return dict(row)
