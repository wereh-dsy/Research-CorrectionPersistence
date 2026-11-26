# Qwen3.5-4B CorrectionPersistence Prompt Smoke Test

- Started: `2026-11-25T20:14:54.191738+08:00`
- Model: `qwen3.5-4b-q8`
- Base URL: `http://127.0.0.1:8080/v1`
- Adapter: `agent.llm.OpenAICompatibleLLM.generate()`
- Request contract: `max_tokens=4096`, `temperature=0.1`, no `response_format`, existing `extra_body` retained

## Results

| Stage | Call | Strict JSON | Schema | Semantic checks | Time (s) |
|---|---:|---:|---:|---:|---:|
| Extraction | OK | PASS | PASS | PASS | 4.14 |
| C1 Correction | OK | PASS | PASS | PASS | 7.00 |
| C1 Reflection | OK | PASS | PASS | PASS | 7.85 |
| C2 Correction | OK | PASS | PASS | PASS | 6.71 |
| C2 Reflection | OK | PASS | PASS | PASS | 8.06 |
| C3 Correction | OK | PASS | PASS | PASS | 7.60 |
| C3 Reflection | OK | PASS | PASS | PASS | 8.13 |

## Validation issues

No validation errors were recorded. This is a smoke test, not a full experiment result.

## Scope and limitations

- Uses the supplied production prompt text and imports the project's actual `agent.llm.OpenAICompatibleLLM` adapter.
- Uses the existing S002 seed memory, C1/C2/C3 correction texts, and T01-T24 interactions from the attached run artifacts.
- The user-prompt JSON envelope is reconstructed for this isolated test. The project's `main.py` and memory-manager orchestration were not supplied, so exact production prompt assembly is not verified.
- Extraction uses normalized F1-F3 seed-memory summaries, not verbatim original user messages; its result is only a schema/prompt smoke test.
- No behavior probes are run, and no production memory, run artifact, or experiment state is modified.
- The test intentionally does not set `response_format=json_object`, because the supplied production `generate()` implementation does not set it.
