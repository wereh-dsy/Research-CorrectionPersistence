
import sqlite3

from storage.database import initialize_database


def test_experiment_tables_created(tmp_path):

    db_path = tmp_path / "experiment.db"

    initialize_database(db_path)

    connection = sqlite3.connect(db_path)

    tables = {
        row[0]
        for row in connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()
    }

    connection.close()

    assert "experiment_runs" in tables
    assert "llm_calls" in tables
    assert "snapshots" in tables
    assert "operations" in tables


def test_llm_calls_require_valid_run(tmp_path):

    db_path = tmp_path / "experiment.db"

    initialize_database(db_path)

    connection = sqlite3.connect(db_path)

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    try:
        connection.execute(
            """
            INSERT INTO llm_calls (
                call_id,
                run_id,
                purpose,
                provider,
                model,
                system_prompt,
                user_prompt,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "CALL001",
                "NON_EXISTENT_RUN",
                "memory_extraction",
                "deepseek",
                "deepseek-flash",
                "system",
                "user",
                "2026-11-23T00:00:00+00:00",
            ),
        )

        connection.commit()

    except sqlite3.IntegrityError:
        pass

    else:
        raise AssertionError(
            "Invalid run_id should be rejected."
        )

    finally:
        connection.close()
