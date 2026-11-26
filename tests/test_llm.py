
from agent.llm import MockLLM, create_llm


def test_mock_response():

    llm = MockLLM(["Hello"])

    result = llm.generate(
        "system",
        "test",
    )

    assert result == "Hello"


def test_mock_records_calls():

    llm = MockLLM()

    llm.generate(
        "system",
        "test",
    )

    assert len(llm.calls) == 1


def test_factory_defaults_to_mock():

    llm = create_llm(mode="mock")

    assert isinstance(llm, MockLLM)
