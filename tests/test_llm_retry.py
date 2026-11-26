from types import SimpleNamespace
import sys
import types

import pytest

# The tests inject a fake client, so a minimal OpenAI import stub is sufficient
# in lightweight test environments where the SDK is not installed.
if "openai" not in sys.modules:
    try:
        import openai  # noqa: F401
    except ImportError:
        openai_stub = types.ModuleType("openai")
        openai_stub.OpenAI = object
        sys.modules["openai"] = openai_stub

from agent.llm import LLMSettings, OpenAICompatibleLLM


class ConnectError(Exception):
    pass


class ReadTimeout(Exception):
    pass


class BadRequestError(Exception):
    status_code = 400
    response = object()


class CallRepository:
    def __init__(self):
        self.records = []

    def save_call(self, record):
        self.records.append(record)


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def response(text="ok"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=None,
        model="fake-model",
    )


def make_llm(outcomes, repository=None, sleeps=None):
    completions = FakeCompletions(outcomes)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    sleeps = sleeps if sleeps is not None else []
    llm = OpenAICompatibleLLM(
        LLMSettings(api_key="test", base_url="https://example.invalid", model="fake-model"),
        call_repository=repository,
        run_id="run-test" if repository is not None else None,
        client=client,
        max_connect_attempts=3,
        retry_base_delay=0,
        retry_max_delay=0,
        sleep_fn=lambda delay: sleeps.append(delay),
        uniform_fn=lambda low, high: 1.0,
    )
    return llm, completions, sleeps


def test_connect_error_is_retried_and_logical_call_is_saved_once():
    repository = CallRepository()
    llm, client, sleeps = make_llm(
        [ConnectError("DNS lookup failed"), response("recovered")],
        repository=repository,
    )

    result = llm.generate("system", "user", purpose="reflection")

    assert result == "recovered"
    assert client.calls == 2
    assert len(sleeps) == 1
    assert len(repository.records) == 1
    assert repository.records[0]["error"] is None


def test_http_business_error_is_not_retried():
    repository = CallRepository()
    error = BadRequestError("invalid request")
    llm, client, _ = make_llm([error, response()], repository=repository)

    with pytest.raises(BadRequestError):
        llm.generate("system", "user", purpose="reflection")

    assert client.calls == 1
    assert len(repository.records) == 1
    assert getattr(error, "outcome_unknown") is False
    assert getattr(error, "retry_safe") is False


def test_read_timeout_is_not_retried_and_marks_unknown_outcome():
    repository = CallRepository()
    error = ReadTimeout("response timed out")
    llm, client, _ = make_llm([error, response()], repository=repository)

    with pytest.raises(ReadTimeout):
        llm.generate("system", "user", purpose="reflection")

    assert client.calls == 1
    assert len(repository.records) == 1
    assert getattr(error, "outcome_unknown") is True
    assert getattr(error, "retry_safe") is False


def test_success_without_retry_is_logged_once():
    repository = CallRepository()
    llm, client, _ = make_llm([response("ok")], repository=repository)

    assert llm.generate("system", "user") == "ok"
    assert client.calls == 1
    assert len(repository.records) == 1


def test_connect_error_exhaustion_is_safe_to_retry():
    repository = CallRepository()
    error = ConnectError("DNS lookup failed")
    llm, client, _ = make_llm(
        [ConnectError("first"), ConnectError("second"), error],
        repository=repository,
    )

    with pytest.raises(ConnectError):
        llm.generate("system", "user", purpose="reflection")

    assert client.calls == 3
    assert len(repository.records) == 1
    assert getattr(error, "retry_safe") is True
    assert getattr(error, "outcome_unknown") is False


def test_keyboard_interrupt_during_request_marks_unknown():
    repository = CallRepository()
    llm, client, _ = make_llm([KeyboardInterrupt()], repository=repository)

    with pytest.raises(KeyboardInterrupt) as captured:
        llm.generate("system", "user", purpose="behavior_probe")

    assert client.calls == 1
    assert len(repository.records) == 1
    assert getattr(captured.value, "outcome_unknown") is True
    assert getattr(captured.value, "retry_safe") is False


def test_openai_client_uses_separate_timeouts_and_disables_sdk_retries(monkeypatch):
    import agent.llm as llm_module

    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_module, "OpenAI", FakeOpenAI)

    # The timeout configuration can be tested without installing httpx in
    # the test environment. Production API mode imports the real package
    # lazily when it constructs the OpenAI transport.
    class FakeTimeout:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_httpx = types.ModuleType("httpx")
    fake_httpx.Timeout = FakeTimeout
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    monkeypatch.setenv("LLM_TOTAL_TIMEOUT_SECONDS", "75")
    monkeypatch.setenv("LLM_CONNECT_TIMEOUT_SECONDS", "7")
    monkeypatch.setenv("LLM_READ_TIMEOUT_SECONDS", "75")
    monkeypatch.setenv("LLM_WRITE_TIMEOUT_SECONDS", "25")
    monkeypatch.setenv("LLM_POOL_TIMEOUT_SECONDS", "9")

    OpenAICompatibleLLM(
        LLMSettings(
            api_key="test",
            base_url="https://example.invalid/v1",
            model="test-model",
        )
    )

    timeout = captured["timeout"]
    assert timeout.connect == 7
    assert timeout.read == 75
    assert timeout.write == 25
    assert timeout.pool == 9
    assert captured["max_retries"] == 0


def test_server_error_is_not_retried_and_marks_outcome_unknown():
    class ServerError(Exception):
        status_code = 503
        response = object()

    repository = CallRepository()
    error = ServerError("upstream unavailable")
    llm, client, _ = make_llm([error, response()], repository=repository)

    with pytest.raises(ServerError):
        llm.generate("system", "user", purpose="reflection")

    assert client.calls == 1
    assert len(repository.records) == 1
    assert getattr(error, "outcome_unknown") is True
    assert getattr(error, "retry_safe") is False


def test_httpx_is_required_only_when_building_real_api_transport(monkeypatch):
    import builtins
    import agent.llm as llm_module

    original_import = builtins.__import__

    def import_without_httpx(name, *args, **kwargs):
        if name == "httpx":
            raise ImportError("simulated missing httpx")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_httpx)

    with pytest.raises(RuntimeError, match="API mode requires the 'httpx' package"):
        llm_module._build_http_timeout()
