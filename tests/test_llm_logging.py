
from types import SimpleNamespace

from agent.llm import (
    LLMSettings,
    OpenAICompatibleLLM,
)

from storage.run_repository import ExperimentRunRepository
from storage.call_repository import LLMCallRepository


class FakeResponse:

    def __init__(self):

        self.choices = [
            SimpleNamespace(
                message=SimpleNamespace(
                    content="测试响应成功"
                )
            )
        ]

        self.usage = SimpleNamespace(
            prompt_tokens=120,
            completion_tokens=35,
        )

        self.model = "deepseek-flash"

    def model_dump_json(self):
        return (
            '{"content":"测试响应成功",'
            '"model":"deepseek-flash"}'
        )


class FakeCompletions:

    def create(self, **kwargs):
        return FakeResponse()


class FakeClient:

    def __init__(self):
        self.chat = SimpleNamespace(
            completions=FakeCompletions()
        )


def test_api_call_is_logged(tmp_path):

    db_path = tmp_path / "test.db"

    run_repo = ExperimentRunRepository(db_path)
    call_repo = LLMCallRepository(db_path)

    run_id = run_repo.create_run(
        "S001",
        "C1",
        "deepseek",
        "deepseek-flash",
    )

    settings = LLMSettings(
        api_key="test-key",
        base_url="https://api.deepseek.com",
        model="deepseek-flash",
    )

    llm = OpenAICompatibleLLM(
        settings,
        call_repository=call_repo,
        run_id=run_id,
        client=FakeClient(),
    )

    result = llm.generate(
        "You are a test assistant.",
        "Reply with a test message.",
        purpose="memory_extraction",
    )

    assert result == "测试响应成功"

    records = call_repo.list_calls(run_id)

    assert len(records) == 1

    record = records[0]

    assert record["purpose"] == "memory_extraction"
    assert record["input_tokens"] == 120
    assert record["output_tokens"] == 35
    assert record["latency_ms"] >= 0
    assert "测试响应成功" in record["raw_response"]
    assert record["error"] is None
