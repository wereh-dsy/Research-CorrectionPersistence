import importlib
import sqlite3

import pytest


def make_repository(monkeypatch, tmp_path):
    import storage.database as database_module

    db_path = str(tmp_path / "runs.sqlite")

    def initialize_database(path=None):
        connection = sqlite3.connect(path or db_path)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_runs (
                run_id TEXT PRIMARY KEY,
                scenario_id TEXT NOT NULL,
                condition_name TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                parameters_json TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL
            )
            """
        )
        connection.commit()
        connection.close()

    def get_connection(path=None):
        connection = sqlite3.connect(path or db_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(database_module, "initialize_database", initialize_database)
    monkeypatch.setattr(database_module, "get_connection", get_connection)

    import storage.run_repository as repository_module
    importlib.reload(repository_module)
    return repository_module.ExperimentRunRepository(db_path)


def test_interrupted_run_can_be_resumed(monkeypatch, tmp_path):
    repository = make_repository(monkeypatch, tmp_path)
    run_id = repository.create_run("S002", "C1", "provider", "model", {})

    repository.finish_run(run_id, status="interrupted")
    repository.resume_run(run_id)

    assert repository.get_run(run_id)["status"] == "running"


def test_needs_review_requires_explicit_approval(monkeypatch, tmp_path):
    repository = make_repository(monkeypatch, tmp_path)
    run_id = repository.create_run("S002", "C1", "provider", "model", {})

    repository.finish_run(run_id, status="needs_review")

    with pytest.raises(ValueError, match="explicit allow_needs_review"):
        repository.resume_run(run_id)

    repository.resume_run(run_id, allow_needs_review=True)
    assert repository.get_run(run_id)["status"] == "running"
