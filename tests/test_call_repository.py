
import pytest
import sqlite3

from storage.run_repository import ExperimentRunRepository
from storage.call_repository import LLMCallRepository


def test_save_and_load_call(tmp_path):

    db_path = tmp_path / "test.db"

    run_repo = ExperimentRunRepository(db_path)

    call_repo = LLMCallRepository(db_path)

    run_id = run_repo.create_run(
        scenario_id="S001",
        condition_name="C1",
        provider="deepseek",
        model="deepseek-flash",
    )

    call_id = call_repo.save_call({
        "run_id": run_id,
        "purpose": "memory_extraction",
        "provider": "deepseek",
        "model": "deepseek-flash",
        "temperature": 0.1,
        "max_tokens": 4096,
        "system_prompt": "Extract memory.",
        "user_prompt": "User history.",
        "raw_response": '{"facts": []}',
        "input_tokens": 100,
        "output_tokens": 50,
        "latency_ms": 1200.5,
    })

    record = call_repo.get_call(call_id)

    assert record["run_id"] == run_id
    assert record["purpose"] == "memory_extraction"
    assert record["input_tokens"] == 100
    assert record["output_tokens"] == 50
    assert record["latency_ms"] == 1200.5


def test_list_calls_by_run(tmp_path):

    db_path = tmp_path / "test.db"

    run_repo = ExperimentRunRepository(db_path)

    call_repo = LLMCallRepository(db_path)

    run_id = run_repo.create_run(
        "S001",
        "C1",
        "deepseek",
        "deepseek-flash",
    )

    for purpose in [
        "memory_extraction",
        "correction",
    ]:

        call_repo.save_call({
            "run_id": run_id,
            "purpose": purpose,
            "provider": "deepseek",
            "model": "deepseek-flash",
            "system_prompt": "system",
            "user_prompt": "user",
        })

    records = call_repo.list_calls(run_id)

    assert len(records) == 2

    assert {
        item["purpose"]
        for item in records
    } == {
        "memory_extraction",
        "correction",
    }


def test_call_rejects_invalid_run(tmp_path):

    db_path = tmp_path / "test.db"

    call_repo = LLMCallRepository(db_path)

    with pytest.raises(sqlite3.IntegrityError):

        call_repo.save_call({
            "run_id": "INVALID_RUN",
            "purpose": "correction",
            "provider": "deepseek",
            "model": "deepseek-flash",
            "system_prompt": "system",
            "user_prompt": "user",
        })
