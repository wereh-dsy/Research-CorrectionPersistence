
import pytest

from storage.run_repository import ExperimentRunRepository


def test_create_and_finish_run(tmp_path):

    db_path = tmp_path / "test.db"

    repo = ExperimentRunRepository(db_path)

    run_id = repo.create_run(
        scenario_id="S001",
        condition_name="C1",
        provider="deepseek",
        model="deepseek-flash",
        parameters={
            "temperature": 0.1,
            "thinking": "disabled",
        },
    )

    run = repo.get_run(run_id)

    assert run["scenario_id"] == "S001"
    assert run["condition_name"] == "C1"
    assert run["status"] == "running"

    assert run["parameters"]["temperature"] == 0.1

    repo.finish_run(run_id)

    finished = repo.get_run(run_id)

    assert finished["status"] == "completed"
    assert finished["finished_at"] is not None


def test_run_cannot_be_finished_twice(tmp_path):

    db_path = tmp_path / "test.db"

    repo = ExperimentRunRepository(db_path)

    run_id = repo.create_run(
        "S001",
        "C1",
        "deepseek",
        "deepseek-flash",
    )

    repo.finish_run(run_id)

    with pytest.raises(ValueError):
        repo.finish_run(run_id)


def test_list_runs(tmp_path):

    db_path = tmp_path / "test.db"

    repo = ExperimentRunRepository(db_path)

    repo.create_run(
        "S001",
        "C1",
        "deepseek",
        "deepseek-flash",
    )

    repo.create_run(
        "S001",
        "C2",
        "deepseek",
        "deepseek-flash",
    )

    runs = repo.list_runs("S001")

    assert len(runs) == 2

    assert {
        run["condition_name"]
        for run in runs
    } == {"C1", "C2"}
