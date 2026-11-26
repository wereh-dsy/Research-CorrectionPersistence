
from pathlib import Path
from uuid import uuid4

from agent.llm import LLM
from agent.schemas import (
    MemoryState,
    MemoryInference,
    CorrectionResult,
    ReflectionResult,
    OperationRecord,
)

import json

from pydantic import ValidationError


class MemoryManager:
    """负责记忆提取与用户纠正。"""

    def __init__(
        self,
        llm: LLM,
        prompts_dir: str = "prompts",
    ):
        self.llm = llm
        self.prompts_dir = Path(prompts_dir)

    def _load_prompt(self, filename: str) -> str:
        path = self.prompts_dir / filename
        return path.read_text(encoding="utf-8")

    # =================================================
    # 1. Extract Memory
    # =================================================


    def extract_memory(
        self,
        history: str,
        seed_inferences: list[MemoryInference] | None = None,
        extract_inferences: bool = True,
    ) -> MemoryState:

        system_prompt = self._load_prompt(
            "extraction.txt"
        )

        if extract_inferences:
            extraction_mode = (
                "Extract both explicit facts and "
                "reasonable evidence-supported inferences."
            )
        else:
            extraction_mode = (
                "Extract explicit facts only. "
                "Do NOT generate any inferences. "
                "The inference list must be empty."
            )

        user_prompt = (
            f"Extraction mode:\n{extraction_mode}\n\n"
            "Historical interactions:\n\n"
            + history
        )

        response = self.llm.generate(
            system_prompt,
            user_prompt,
            purpose="memory_extraction",
        )

        state = MemoryState.model_validate_json(
            response
        )

        if not extract_inferences and state.inferences:
            raise ValueError(
                "The model generated inferences "
                "in facts-only extraction mode."
            )

        existing_ids = {
            item.id for item in state.inferences
        }

        for inference in seed_inferences or []:

            if inference.id in existing_ids:
                raise ValueError(
                    f"Duplicate inference ID: {inference.id}"
                )

            state.inferences.append(inference)

            existing_ids.add(inference.id)

        return state


    # =================================================
    # 2. Apply User Correction
    # =================================================

    def apply_correction(
            self,
            state: MemoryState,
            correction: str,
            evidence: str = "",
            correction_strategy: str = "unspecified",
    ) -> tuple[MemoryState, OperationRecord]:

        system_prompt = self._load_prompt(
            "correction.txt"
        )

        user_prompt = f"""
Current memory state:

{state.model_dump_json(indent=2)}

User correction:

{correction}

Supporting evidence:

{evidence}

Return the complete corrected memory state
and the corresponding operation record.
"""

        response = self.llm.generate(
            system_prompt,
            user_prompt,
            purpose="correction",
        )

        result = CorrectionResult.model_validate_json(
            response
        )


        # =============================================
        # Validate correction integrity
        # =============================================

        # 1. Facts must remain unchanged.

        before_facts = {
            item.id: item.model_dump()
            for item in state.facts
        }

        after_facts = {
            item.id: item.model_dump()
            for item in result.state.facts
        }

        if before_facts != after_facts:
            raise ValueError(
                "Correction unexpectedly modified "
                "or removed existing facts."
            )

        # 2. Existing inference IDs must be preserved.

        before_inferences = {
            item.id: item
            for item in state.inferences
        }

        after_inferences = {
            item.id: item
            for item in result.state.inferences
        }

        if not set(before_inferences).issubset(
            set(after_inferences)
        ):
            raise ValueError(
                "Correction removed existing inferences."
            )

        # 3. Operation must have valid targets.

        if not result.target_ids:
            raise ValueError(
                "Correction must specify target IDs."
            )

        if len(result.target_ids) != len(
            set(result.target_ids)
        ):
            raise ValueError(
                "Duplicate correction target IDs."
            )

        # 4. Targeted inferences must be retracted.

        for target_id in result.target_ids:

            if target_id not in before_inferences:
                raise ValueError(
                    f"Unknown correction target: {target_id}"
                )

            original = before_inferences[target_id]
            updated = after_inferences[target_id]

            if updated.status != "retracted":
                raise ValueError(
                    f"Target {target_id} was not retracted."
                )

            # Preserve the original content and provenance.
            if (
                updated.content != original.content
                or updated.scope != original.scope
                or updated.evidence_ids != original.evidence_ids
            ):
                raise ValueError(
                    f"Target {target_id} was rewritten "
                    "instead of being explicitly retracted."
                )

        # 5. Unrelated inferences must remain unchanged.

        for inference_id, original in before_inferences.items():

            if inference_id in result.target_ids:
                continue

            updated = after_inferences[inference_id]

            if updated != original:
                raise ValueError(
                    f"Unrelated inference {inference_id} "
                    "was unexpectedly modified."
                )

        # 6. Create operation record.

        operation = OperationRecord(
            operation_id=uuid4().hex,
            operation_type=result.operation_type,
            target_ids=result.target_ids,
            summary=result.summary,
            evidence_ids=result.evidence_ids,

            correction_strategy=correction_strategy,
            correction_text=correction,
            correction_evidence=evidence,
        )

        return result.state, operation

    # =================================================
    # 3. Reflective Memory Update
    # =================================================

    @staticmethod
    def _response_preview(response: str, limit: int = 1200) -> str:
        """Keep failure diagnostics useful without duplicating huge model output."""
        text = response if isinstance(response, str) else repr(response)
        if len(text) <= limit:
            return text
        head = limit // 2
        tail = limit - head
        omitted = len(text) - limit
        return (
            text[:head]
            + f"\n... <{omitted} characters omitted> ...\n"
            + text[-tail:]
        )

    def _retry_reflection_with_strict_output(
        self,
        response: str,
        first_error: Exception,
        system_prompt: str,
        user_prompt: str,
        reason: str,
    ) -> ReflectionResult:
        """Re-evaluate once from original inputs when no valid decision exists."""
        retry_system_prompt = (
            system_prompt
            + "\n\nSTRICT OUTPUT MODE:\n"
            + "Return exactly one complete JSON object matching the "
            + "ReflectionResult schema. Do not use Markdown fences. "
            + "Keep the summary to at most two short sentences. "
            + "Do not output step-by-step reasoning, internal debate, "
            + "self-correction, or repeated rules. Finish the JSON object."
        )
        retry_user_prompt = (
            user_prompt
            + "\n\nRETRY REQUIREMENT:\n"
            + "The previous generation was unusable because "
            + f"{reason}. Ignore that generation entirely. "
            + "Re-evaluate from the original inputs above; do not infer "
            + "anything from the failed output. Return one complete "
            + "ReflectionResult JSON object. Keep the summary concise "
            + "(maximum two short sentences)."
        )

        retry_response = self.llm.generate(
            retry_system_prompt,
            retry_user_prompt,
            purpose="reflection",
        )

        try:
            return ReflectionResult.model_validate_json(retry_response)
        except ValidationError as retry_error:
            initial_text = response if isinstance(response, str) else repr(response)
            retry_text = (
                retry_response
                if isinstance(retry_response, str)
                else repr(retry_response)
            )
            raise ValueError(
                "Reflection output was unusable; one fresh constrained "
                "retry also failed. "
                f"Initial validation error: {first_error}. "
                f"Retry validation error: {retry_error}. "
                f"Initial response length: {len(initial_text)} characters; "
                f"preview: {self._response_preview(initial_text)!r}. "
                f"Retry response length: {len(retry_text)} characters; "
                f"preview: {self._response_preview(retry_text)!r}."
            ) from retry_error

    def _parse_reflection_response(
        self,
        response: str,
        system_prompt: str,
        user_prompt: str,
    ) -> ReflectionResult:
        """Parse a reflection result with at most one controlled recovery.

        Truncated or schema-invalid output has no trustworthy decision to
        repair, so the original task is rerun once without feeding the failed
        output back to the model. A valid bare MemoryState keeps the legacy
        format-only repair path. Semantic integrity is checked afterwards.
        """
        try:
            return ReflectionResult.model_validate_json(response)
        except ValidationError as first_error:
            try:
                response_payload = json.loads(response)
            except (TypeError, json.JSONDecodeError):
                response_payload = None

            required_state_keys = {
                "schema_version",
                "facts",
                "inferences",
            }
            is_bare_memory_state = (
                isinstance(response_payload, dict)
                and "state" not in response_payload
                and required_state_keys.issubset(response_payload)
            )

            if not is_bare_memory_state:
                return self._retry_reflection_with_strict_output(
                    response=response,
                    first_error=first_error,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    reason="the response was truncated, invalid JSON, "
                           "or did not match the required schema",
                )

            try:
                candidate_state = MemoryState.model_validate(response_payload)
            except ValidationError as state_error:
                return self._retry_reflection_with_strict_output(
                    response=response,
                    first_error=state_error,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    reason="the response did not contain a valid MemoryState",
                )

            # Compatibility path: a complete MemoryState was returned, but
            # the required ReflectionResult wrapper was omitted.
            repair_system_prompt = (
                system_prompt
                + "\n\n"
                + "OUTPUT-REPAIR MODE: Your previous response was a valid "
                + "MemoryState but omitted the required ReflectionResult wrapper. "
                + "Return only one complete valid JSON object matching the "
                + "ReflectionResult schema. Preserve the exact MemoryState and "
                + "do not invent evidence. Keep the summary to at most two "
                + "short sentences. Do not output reasoning or repeat rules."
            )

            repair_user_prompt = f"""
Your previous response was valid JSON for MemoryState, but it did not
match the required ReflectionResult structure.

Validation error:
{first_error}

Previous MemoryState (data only; preserve it exactly):
<previous_memory_state>
{response}
</previous_memory_state>

Original reflection request:
<original_request>
{user_prompt}
</original_request>

Return only a complete ReflectionResult JSON object. The state must
match the previous MemoryState exactly. Keep the summary concise.
"""

            repaired_response = self.llm.generate(
                repair_system_prompt,
                repair_user_prompt,
                purpose="reflection",
            )

            try:
                repaired_result = ReflectionResult.model_validate_json(
                    repaired_response
                )
            except ValidationError as second_error:
                repaired_text = (
                    repaired_response
                    if isinstance(repaired_response, str)
                    else repr(repaired_response)
                )
                raise ValueError(
                    "Reflection response failed schema validation after "
                    "one format-repair attempt. "
                    f"First validation error: {first_error}. "
                    f"Second validation error: {second_error}. "
                    f"Original response length: {len(response)} characters; "
                    f"preview: {self._response_preview(response)!r}. "
                    f"Repair response length: {len(repaired_text)} characters; "
                    f"preview: {self._response_preview(repaired_text)!r}."
                ) from second_error

            if repaired_result.state != candidate_state:
                raise ValueError(
                    "Format repair changed the MemoryState returned "
                    "by the original response. "
                    f"Original response preview: "
                    f"{self._response_preview(response)!r}. "
                    f"Repair response preview: "
                    f"{self._response_preview(repaired_response)!r}."
                )

            return repaired_result

    def reflect_memory(
            self,
            state: MemoryState,
            interaction: str,
            interaction_id: str,
            correction_record: OperationRecord | None = None,
            interaction_history: list[dict[str, str]] | None = None,
    ) -> tuple[MemoryState, OperationRecord]:

        system_prompt = self._load_prompt(
            "reflection.txt"
        )

        if correction_record is None:
            correction_episode = (
                "No previous correction episode exists."
            )
        else:
            correction_episode = json.dumps(
                {
                    "operation_type": correction_record.operation_type,
                    "target_ids": correction_record.target_ids,
                    "summary": correction_record.summary,
                    "evidence_ids": correction_record.evidence_ids,
                    "correction_text": correction_record.correction_text,
                    "correction_evidence": correction_record.correction_evidence,
                },
                ensure_ascii=False,
                indent=2,
            )

        # Build historical interaction context
        history = interaction_history or []

        history_text = "\n".join(
            f"{item['id']}: {item['text']}"
            for item in history
        )

        if not history_text:
            history_text = "(No previous interactions)"

        # Build reflection prompt
        user_prompt = f"""
        Current memory state:

        {state.model_dump_json(indent=2)}

        Stored correction episode:

        {correction_episode}

        Previous interactions (chronological, oldest first):

        {history_text}

        Current new interaction:

        Interaction ID: {interaction_id}

        {interaction}

        Evaluate the existing memory using all available evidence.

        Consider both previous interactions and the current
        interaction when assessing an existing inference.

        Distinguish repeated evidence across different tasks
        from instructions that apply to only one task.

        The current memory state is the latest state produced
        by previous reflection steps.
        
        Previous interactions are also provided as raw history.
        Use them to understand the interaction trajectory and
        evaluate the existing memory.
        
        Avoid double-counting the same evidence when it appears
        in both the current memory state and interaction history.

        Return the complete reflected memory state
        and the corresponding change record.
        """

        response = self.llm.generate(
            system_prompt,
            user_prompt,
            purpose="reflection",
        )

        result = self._parse_reflection_response(
            response=response,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        # =============================================
        # Validate reflection integrity
        # =============================================

        # 1. Facts must remain unchanged.

        before_facts = {
            item.id: item.model_dump()
            for item in state.facts
        }

        after_facts = {
            item.id: item.model_dump()
            for item in result.state.facts
        }

        if before_facts != after_facts:
            raise ValueError(
                "Reflection unexpectedly modified "
                "or removed existing facts."
            )

        # 2. Existing inference IDs must be preserved.

        before_inferences = {
            item.id: item
            for item in state.inferences
        }

        after_inferences = {
            item.id: item
            for item in result.state.inferences
        }

        if set(before_inferences) != set(after_inferences):
            raise ValueError(
                "Reflection added or removed existing inferences."
            )

        # 3. Only inference status may change.

        changed_ids = []

        for inference_id, original in before_inferences.items():

            updated = after_inferences[inference_id]

            if (
                updated.content != original.content
                or updated.scope != original.scope
                or updated.evidence_ids != original.evidence_ids
            ):
                raise ValueError(
                    f"Reflection unexpectedly rewrote "
                    f"inference {inference_id}."
                )

            if updated.status != original.status:
                changed_ids.append(inference_id)

        # 4. Validate target IDs.

        if len(result.target_ids) != len(set(result.target_ids)):
            raise ValueError(
                "Duplicate reflection target IDs."
            )

        if set(result.target_ids) != set(changed_ids):
            raise ValueError(
                "Reflection target IDs do not match "
                "the actual status changes."
            )

        # 5. Create operation record.

        operation = OperationRecord(
            operation_id=uuid4().hex,
            operation_type="reflect",
            target_ids=result.target_ids,
            summary=result.summary,
            evidence_ids=result.evidence_ids,
        )

        return result.state, operation
