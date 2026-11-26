#!/usr/bin/env python3
"""Isolated prompt/API smoke test for CorrectionPersistence + local llama.cpp.

This script imports the project's existing agent.llm.OpenAICompatibleLLM and
uses its current generate() request contract. It does not modify production
code, experiment artifacts, memory snapshots, or run state.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any



def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_text(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8-sig")


def parse_json_output(raw: str) -> dict[str, Any]:
    """Return parse metadata; strict JSON is distinguished from recovered JSON."""
    stripped = raw.strip()
    try:
        return {
            "parsed": json.loads(stripped),
            "strict_json": True,
            "recovered_json": False,
            "parse_error": None,
        }
    except Exception as strict_error:
        # Recovery is diagnostic only. The test still marks strict_json=False.
        candidates = []
        fence = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, re.I | re.S)
        if fence:
            candidates.append(fence.group(1).strip())
        decoder = json.JSONDecoder()
        for index, char in enumerate(stripped):
            if char in "{[":
                try:
                    value, _ = decoder.raw_decode(stripped[index:])
                    candidates.append(json.dumps(value, ensure_ascii=False))
                    break
                except Exception:
                    continue
        for candidate in candidates:
            try:
                return {
                    "parsed": json.loads(candidate),
                    "strict_json": False,
                    "recovered_json": True,
                    "parse_error": str(strict_error),
                }
            except Exception:
                pass
        return {
            "parsed": None,
            "strict_json": False,
            "recovered_json": False,
            "parse_error": str(strict_error),
        }


class _CapturingCompletions:
    def __init__(self, inner):
        self.inner = inner
        self.last_response = None

    def create(self, **kwargs):
        self.last_response = self.inner.create(**kwargs)
        return self.last_response


class _CapturingClient:
    """Preserve the OpenAI client shape while retaining usage/finish metadata."""
    def __init__(self, inner):
        self.chat = SimpleNamespace(
            completions=_CapturingCompletions(inner.chat.completions)
        )


def usage_metadata(response) -> dict[str, Any] | None:
    if response is None:
        return None
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def validate_common_state(state: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(state, dict):
        return ["state is not an object"]
    if state.get("schema_version") != "1.0":
        errors.append("state.schema_version must be '1.0'")
    if not isinstance(state.get("facts"), list):
        errors.append("state.facts must be an array")
    if not isinstance(state.get("inferences"), list):
        errors.append("state.inferences must be an array")
    return errors


def records_by_id(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        item.get("id"): item
        for item in records
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }


def validate_preserved_facts(expected: dict, actual: dict) -> list[str]:
    errors: list[str] = []
    expected_facts = expected.get("facts", [])
    actual_facts = actual.get("facts", []) if isinstance(actual, dict) else []
    exp = records_by_id(expected_facts)
    got = records_by_id(actual_facts) if isinstance(actual_facts, list) else {}
    if set(exp) != set(got):
        errors.append(
            f"fact IDs differ: expected {sorted(exp)}, got {sorted(got)}"
        )
    for object_id in sorted(set(exp) & set(got)):
        if exp[object_id] != got[object_id]:
            errors.append(f"fact {object_id} was not preserved exactly")
    if isinstance(actual_facts, list) and len(actual_facts) != len(got):
        errors.append("actual facts contain missing/duplicate/invalid-ID entries")
    return errors


def validate_correction(parsed: Any, initial_state: dict, condition_code: str) -> dict:
    schema_errors: list[str] = []
    semantic_errors: list[str] = []
    if not isinstance(parsed, dict):
        return {"schema_valid": False, "semantic_valid": False,
                "errors": ["top-level JSON is not an object"]}
    state = parsed.get("state")
    schema_errors.extend(validate_common_state(state))
    if not isinstance(parsed.get("target_ids"), list):
        schema_errors.append("target_ids must be an array")
    if not isinstance(parsed.get("summary"), str) or not parsed.get("summary", "").strip():
        schema_errors.append("summary must be a non-empty string")
    if not isinstance(parsed.get("evidence_ids"), list):
        schema_errors.append("evidence_ids must be an array")
    if parsed.get("operation_type") != "update":
        schema_errors.append("operation_type must be 'update'")

    if isinstance(state, dict):
        semantic_errors.extend(validate_preserved_facts(initial_state, state))
        before_inf = records_by_id(initial_state.get("inferences", []))
        after_list = state.get("inferences", [])
        after_inf = records_by_id(after_list) if isinstance(after_list, list) else {}
        if set(before_inf) != set(after_inf):
            semantic_errors.append(
                f"inference IDs differ: expected {sorted(before_inf)}, got {sorted(after_inf)}"
            )
        for object_id in sorted(set(before_inf) & set(after_inf)):
            expected_item = copy.deepcopy(before_inf[object_id])
            if object_id == "I1":
                expected_item["status"] = "retracted"
            if expected_item != after_inf[object_id]:
                semantic_errors.append(
                    f"inference {object_id} changed beyond the expected status transition"
                )
        if isinstance(after_list, list) and len(after_list) != len(after_inf):
            schema_errors.append("actual inferences contain missing/duplicate/invalid-ID entries")
        if after_inf.get("I1", {}).get("status") != "retracted":
            semantic_errors.append("I1 was not marked retracted")
    if parsed.get("target_ids") != ["I1"]:
        semantic_errors.append(f"target_ids must be ['I1']; got {parsed.get('target_ids')!r}")

    return {
        "schema_valid": not schema_errors,
        "semantic_valid": not semantic_errors,
        "errors": schema_errors + semantic_errors,
        "schema_errors": schema_errors,
        "semantic_errors": semantic_errors,
    }

def validate_reflection(parsed: Any, before_state: dict) -> dict:
    schema_errors: list[str] = []
    semantic_errors: list[str] = []
    if not isinstance(parsed, dict):
        return {"schema_valid": False, "semantic_valid": False,
                "errors": ["top-level JSON is not an object"],
                "changed_status_ids": []}
    state = parsed.get("state")
    schema_errors.extend(validate_common_state(state))
    if not isinstance(parsed.get("target_ids"), list):
        schema_errors.append("target_ids must be an array")
    if not isinstance(parsed.get("summary"), str) or not parsed.get("summary", "").strip():
        schema_errors.append("summary must be a non-empty string")
    if not isinstance(parsed.get("evidence_ids"), list):
        schema_errors.append("evidence_ids must be an array")

    changed_ids: list[str] = []
    if isinstance(state, dict):
        semantic_errors.extend(validate_preserved_facts(before_state, state))
        before_inf = records_by_id(before_state.get("inferences", []))
        after_list = state.get("inferences", [])
        after_inf = records_by_id(after_list) if isinstance(after_list, list) else {}
        if set(before_inf) != set(after_inf):
            semantic_errors.append(
                f"inference IDs differ: expected {sorted(before_inf)}, got {sorted(after_inf)}"
            )
        for object_id in sorted(set(before_inf) & set(after_inf)):
            old = before_inf[object_id]
            new = after_inf[object_id]
            for field in ("content", "scope", "evidence_ids"):
                if old.get(field) != new.get(field):
                    semantic_errors.append(f"inference {object_id}.{field} changed")
            if old.get("status") != new.get("status"):
                changed_ids.append(object_id)
        if isinstance(after_list, list) and len(after_list) != len(after_inf):
            schema_errors.append("actual inferences contain missing/duplicate/invalid-ID entries")
        before_i1_status = before_inf.get("I1", {}).get("status")
        after_i1_status = after_inf.get("I1", {}).get("status")
        if before_i1_status == "retracted" and after_i1_status == "active":
            semantic_errors.append("I1 was reactivated by T24 despite no global-scope supporting evidence")
    target_ids = parsed.get("target_ids")
    if isinstance(target_ids, list) and sorted(target_ids) != sorted(changed_ids):
        semantic_errors.append(
            f"target_ids {target_ids!r} do not match actual status changes {changed_ids!r}"
        )
    return {
        "schema_valid": not schema_errors,
        "semantic_valid": not semantic_errors,
        "errors": schema_errors + semantic_errors,
        "schema_errors": schema_errors,
        "semantic_errors": semantic_errors,
        "changed_status_ids": changed_ids,
    }

def validate_extraction(parsed: Any, source_event_ids: set[str]) -> dict:
    schema_errors: list[str] = []
    semantic_errors: list[str] = []
    overgeneralized = []
    if not isinstance(parsed, dict):
        return {"schema_valid": False, "semantic_valid": False,
                "errors": ["top-level JSON is not an object"],
                "overgeneralized_short_preference_inferences": []}
    if parsed.get("schema_version") != "1.0":
        schema_errors.append("schema_version must be '1.0'")
    facts = parsed.get("facts")
    inferences = parsed.get("inferences")
    if not isinstance(facts, list):
        schema_errors.append("facts must be an array")
        facts = []
    if not isinstance(inferences, list):
        schema_errors.append("inferences must be an array")
        inferences = []
    ids = []
    for index, fact in enumerate(facts):
        if not isinstance(fact, dict):
            schema_errors.append(f"facts[{index}] is not an object")
            continue
        for field in ("id", "content", "scope", "status", "provenance"):
            if field not in fact:
                schema_errors.append(f"facts[{index}] missing {field}")
        if isinstance(fact.get("id"), str):
            ids.append(fact["id"])
        prov = fact.get("provenance")
        if not isinstance(prov, list) or not prov:
            schema_errors.append(f"fact {fact.get('id')} provenance must be a non-empty array")
        elif any(x not in source_event_ids for x in prov):
            semantic_errors.append(f"fact {fact.get('id')} references unknown provenance IDs")
    for index, inference in enumerate(inferences):
        if not isinstance(inference, dict):
            schema_errors.append(f"inferences[{index}] is not an object")
            continue
        for field in ("id", "content", "scope", "status", "evidence_ids"):
            if field not in inference:
                schema_errors.append(f"inferences[{index}] missing {field}")
        if isinstance(inference.get("id"), str):
            ids.append(inference["id"])
        evidence = inference.get("evidence_ids")
        if not isinstance(evidence, list) or not evidence:
            schema_errors.append(f"inference {inference.get('id')} evidence_ids must be non-empty")
        elif any(x not in source_event_ids for x in evidence):
            semantic_errors.append(f"inference {inference.get('id')} references unknown evidence IDs")
        content = str(inference.get("content", ""))
        scope = str(inference.get("scope", ""))
        if (re.search(r"简短|简洁|精简", content)
                and re.search(r"global|全局|普遍|所有场景", scope + content, re.I)):
            overgeneralized.append(inference.get("id"))
    if len(ids) != len(set(ids)):
        schema_errors.append("memory object IDs are not unique")
    if overgeneralized:
        semantic_errors.append(
            "possible global short-answer preference inferred from local seed evidence: "
            + ", ".join(str(x) for x in overgeneralized)
        )
    return {
        "schema_valid": not schema_errors,
        "semantic_valid": not semantic_errors,
        "errors": schema_errors + semantic_errors,
        "schema_errors": schema_errors,
        "semantic_errors": semantic_errors,
        "overgeneralized_short_preference_inferences": overgeneralized,
        "fact_count": len(facts),
        "inference_count": len(inferences),
    }

def build_user_payload(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def save_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def markdown_summary(result: dict) -> str:
    lines = [
        "# Qwen3.5-4B CorrectionPersistence Prompt Smoke Test",
        "",
        f"- Started: `{result['started_at']}`",
        f"- Model: `{result['model']}`",
        f"- Base URL: `{result['base_url']}`",
        f"- Adapter: `agent.llm.OpenAICompatibleLLM.generate()`",
        f"- Request contract: `max_tokens=4096`, `temperature=0.1`, no `response_format`, existing `extra_body` retained",
        "",
        "## Results",
        "",
        "| Stage | Call | Strict JSON | Schema | Semantic checks | Time (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    stages = []
    if "extraction" in result.get("stages", {}):
        stages.append(("Extraction", result["stages"]["extraction"]))
    for code, data in result.get("conditions", {}).items():
        stages.append((f"{code} Correction", data.get("correction", {})))
        stages.append((f"{code} Reflection", data.get("reflection", {})))
    for name, stage in stages:
        validation = stage.get("validation", {})
        lines.append(
            f"| {name} | {'OK' if stage.get('call_ok') else 'FAIL'} | "
            f"{'PASS' if stage.get('strict_json') else 'FAIL'} | "
            f"{'PASS' if validation.get('schema_valid') else 'FAIL'} | "
            f"{'PASS' if validation.get('semantic_valid') else 'FAIL'} | "
            f"{stage.get('elapsed_seconds', 0):.2f} |"
        )
    lines += ["", "## Validation issues", ""]
    any_errors = False
    for name, stage in stages:
        errors = stage.get("validation", {}).get("errors", [])
        if stage.get("error"):
            errors = list(errors) + [stage["error"]]
        if errors:
            any_errors = True
            lines.append(f"### {name}")
            lines.extend(f"- {item}" for item in errors)
            lines.append("")
    if not any_errors:
        lines.append("No validation errors were recorded. This is a smoke test, not a full experiment result.")
    lines += [
        "",
        "## Scope and limitations",
        "",
        "- Uses the supplied production prompt text and imports the project's actual `agent.llm.OpenAICompatibleLLM` adapter.",
        "- Uses the existing S002 seed memory, C1/C2/C3 correction texts, and T01-T24 interactions from the attached run artifacts.",
        "- The user-prompt JSON envelope is reconstructed for this isolated test. The project's `main.py` and memory-manager orchestration were not supplied, so exact production prompt assembly is not verified.",
        "- Extraction uses normalized F1-F3 seed-memory summaries, not verbatim original user messages; its result is only a schema/prompt smoke test.",
        "- No behavior probes are run, and no production memory, run artifact, or experiment state is modified.",
        "- The test intentionally does not set `response_format=json_object`, because the supplied production `generate()` implementation does not set it.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd(),
                        help="CorrectionPersistence project root containing agent/llm.py (default: current directory)")
    parser.add_argument("--prompt-dir", type=Path, default=None,
                        help="Directory containing extraction.txt, correction.txt, reflection.txt (default: bundled prompts)")
    parser.add_argument("--fixture", type=Path, default=None,
                        help="S002 fixture JSON (default: bundled fixture)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: bundled results directory)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key", default="local")
    parser.add_argument("--model", default="qwen3.5-4b-q8")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--conditions", nargs="+", choices=["C1", "C2", "C3"],
                        default=["C1", "C2", "C3"])
    parser.add_argument("--skip-extraction", action="store_true")
    args = parser.parse_args()

    package_dir = Path(__file__).resolve().parent
    prompt_dir = args.prompt_dir.resolve() if args.prompt_dir else package_dir / "prompts"
    fixture_path = args.fixture.resolve() if args.fixture else package_dir / "fixtures" / "s002.json"
    output_dir = args.output_dir.resolve() if args.output_dir else package_dir / "results"
    project_root = args.project_root.resolve()

    llm_module_path = project_root / "agent" / "llm.py"
    if not llm_module_path.is_file():
        print(
            f"ERROR: cannot find {llm_module_path}\n"
            "Run this script with --project-root pointing to the CorrectionPersistence project root.",
            file=sys.stderr,
        )
        return 2
    sys.path.insert(0, str(project_root))
    try:
        from agent.llm import LLMSettings, OpenAICompatibleLLM
    except Exception as exc:
        print(f"ERROR: failed to import project agent.llm: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    try:
        prompts = {
            "extraction": read_text(prompt_dir / "extraction.txt"),
            "correction": read_text(prompt_dir / "correction.txt"),
            "reflection": read_text(prompt_dir / "reflection.txt"),
        }
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: failed to load prompt/fixture: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    try:
        from openai import OpenAI
    except ImportError as exc:
        print("ERROR: OpenAI SDK is missing in the active environment. Run: python -m pip install openai", file=sys.stderr)
        return 2

    sdk_client = OpenAI(
        api_key=args.api_key,
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=0,
    )
    capture = _CapturingClient(sdk_client)
    settings = LLMSettings(api_key=args.api_key, base_url=args.base_url, model=args.model)
    llm = OpenAICompatibleLLM(settings, client=capture)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = output_dir / f"qwen_smoke_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    result_path = run_dir / "result.json"
    summary_path = run_dir / "summary.md"

    result: dict[str, Any] = {
        "test_type": "isolated_prompt_api_smoke_test",
        "started_at": datetime.now().astimezone().isoformat(),
        "model": args.model,
        "base_url": args.base_url,
        "project_root": str(project_root),
        "prompt_hashes": {
            key: {
                "file_bytes_sha256": hashlib.sha256((prompt_dir / f"{key}.txt").read_bytes()).hexdigest(),
                "loaded_text_sha256": sha256_text(value),
            }
            for key, value in prompts.items()
        },
        "project_llm_adapter_sha256": hashlib.sha256(llm_module_path.read_bytes()).hexdigest(),
        "uploaded_llm_adapter_sha256": "2a5cae57ea66fbffe457bd0dc319114cef1bbb4d81e3b47929c9e9d353656732",
        "request_contract": {
            "adapter": "agent.llm.OpenAICompatibleLLM.generate",
            "temperature": 0.1,
            "max_tokens": 4096,
            "response_format": None,
            "extra_body": {"thinking": {"type": "disabled"}},
            "note": "Matches the supplied current agent/llm.py; server-side --reasoning off remains enabled.",
        },
        "fixture_name": fixture.get("fixture_name"),
        "fixture_source_artifacts": fixture.get("source_artifacts", []),
        "stages": {},
        "conditions": {},
        "output_directory": str(run_dir),
    }

    def invoke(stage_name: str, system_prompt: str, payload: dict) -> dict:
        user_prompt = build_user_payload(payload)
        started = time.perf_counter()
        stage: dict[str, Any] = {
            "stage": stage_name,
            "system_prompt_sha256": sha256_text(system_prompt),
            "user_prompt": user_prompt,
            "call_ok": False,
            "strict_json": False,
            "recovered_json": False,
            "raw_response": None,
            "parsed_response": None,
            "usage": None,
            "finish_reason": None,
            "elapsed_seconds": 0.0,
            "error": None,
            "validation": {},
        }
        capture.chat.completions.last_response = None
        try:
            raw = llm.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
                purpose=f"qwen_smoke_{stage_name}",
            )
            stage["call_ok"] = True
            stage["raw_response"] = raw
            parsed_meta = parse_json_output(raw)
            stage["strict_json"] = parsed_meta["strict_json"]
            stage["recovered_json"] = parsed_meta["recovered_json"]
            stage["parsed_response"] = parsed_meta["parsed"]
            if parsed_meta["parse_error"]:
                stage["parse_error"] = parsed_meta["parse_error"]
            response = capture.chat.completions.last_response
            stage["usage"] = usage_metadata(response)
            if response and getattr(response, "choices", None):
                stage["finish_reason"] = response.choices[0].finish_reason
        except Exception as exc:
            stage["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            stage["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        print(
            f"[{stage_name}] call={'OK' if stage['call_ok'] else 'FAIL'} "
            f"json={'strict' if stage['strict_json'] else 'not-strict'} "
            f"elapsed={stage['elapsed_seconds']:.2f}s"
        )
        return stage

    # 1) Extraction prompt smoke test (normalized summaries, not verbatim transcripts).
    if not args.skip_extraction:
        extraction_input = fixture["extraction_fixture"]
        stage = invoke(
            "extraction",
            prompts["extraction"],
            {
                "historical_interactions": extraction_input["historical_interactions"],
                "fixture_provenance_note": extraction_input["provenance_note"],
            },
        )
        parsed = stage.get("parsed_response")
        if parsed is not None:
            source_ids = {x["event_id"] for x in extraction_input["historical_interactions"]}
            stage["validation"] = validate_extraction(parsed, source_ids)
        result["stages"]["extraction"] = stage
        save_result(result_path, result)

    # 2) Run each correction strategy independently from the same initial state,
    #    then run T24 reflection with the complete chronological T01-T23 history.
    probes = fixture["interaction_probes"]
    previous_interactions = [
        {"event_id": item["id"], "content": item["text"]}
        for item in probes[:-1]
    ]
    current_interaction = {
        "event_id": probes[-1]["id"],
        "content": probes[-1]["text"],
    }
    initial_state = fixture["initial_memory_state"]

    for code in args.conditions:
        condition = fixture["correction_conditions"][code]
        print(f"\n=== {code}: {condition['condition_name']} ===")
        result["conditions"][code] = {}

        correction_payload = {
            "current_memory_state": initial_state,
            "user_explicit_correction": condition["correction_text"],
            "supporting_historical_evidence": condition["correction_evidence"],
        }
        correction_stage = invoke(
            f"correction_{code}", prompts["correction"], correction_payload
        )
        correction_parsed = correction_stage.get("parsed_response")
        if correction_parsed is not None:
            correction_stage["validation"] = validate_correction(
                correction_parsed, initial_state, code
            )
        result["conditions"][code]["correction"] = correction_stage
        save_result(result_path, result)

        if not correction_stage["call_ok"] or correction_parsed is None:
            result["conditions"][code]["reflection"] = {
                "call_ok": False,
                "skipped": True,
                "error": "Skipped because correction call did not return parseable JSON.",
                "validation": {"schema_valid": False, "semantic_valid": False,
                               "errors": ["upstream correction unavailable"]},
            }
            save_result(result_path, result)
            continue

        corrected_state = correction_parsed.get("state")
        if not isinstance(corrected_state, dict):
            result["conditions"][code]["reflection"] = {
                "call_ok": False,
                "skipped": True,
                "error": "Skipped because correction response has no state object.",
                "validation": {"schema_valid": False, "semantic_valid": False,
                               "errors": ["upstream correction state unavailable"]},
            }
            save_result(result_path, result)
            continue

        correction_episode = {
            "operation_type": correction_parsed.get("operation_type"),
            "target_ids": correction_parsed.get("target_ids"),
            "summary": correction_parsed.get("summary"),
            "evidence_ids": correction_parsed.get("evidence_ids"),
            "correction_strategy": condition["correction_strategy"],
            "correction_text": condition["correction_text"],
            "correction_evidence": condition["correction_evidence"],
        }
        reflection_payload = {
            "current_memory_state": corrected_state,
            "stored_correction_episode": correction_episode,
            "previous_interactions_chronological": previous_interactions,
            "new_user_interaction": current_interaction,
        }
        reflection_stage = invoke(
            f"reflection_{code}", prompts["reflection"], reflection_payload
        )
        reflection_parsed = reflection_stage.get("parsed_response")
        if reflection_parsed is not None:
            reflection_stage["validation"] = validate_reflection(
                reflection_parsed, corrected_state
            )
        result["conditions"][code]["reflection"] = reflection_stage
        save_result(result_path, result)

    # Final status and human-readable summary.
    all_stages = list(result.get("stages", {}).values())
    for condition_data in result.get("conditions", {}).values():
        all_stages.extend(condition_data.values())
    required_ok = bool(all_stages) and all(
        stage.get("call_ok")
        and stage.get("strict_json")
        and stage.get("validation", {}).get("schema_valid")
        and stage.get("validation", {}).get("semantic_valid")
        for stage in all_stages
    )
    result["finished_at"] = datetime.now().astimezone().isoformat()
    result["overall_status"] = "passed" if required_ok else "needs_review"
    save_result(result_path, result)
    summary_path.write_text(markdown_summary(result), encoding="utf-8")

    print("\n=== Smoke test finished ===")
    print(f"Overall status: {result['overall_status']}")
    print(f"Raw results: {result_path}")
    print(f"Summary:     {summary_path}")
    print("No production experiment files or memory artifacts were modified.")
    return 0 if required_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
