
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from agent.llm import create_llm
from agent.memory_manager import MemoryManager
from agent.schemas import MemoryState, OperationRecord

from storage.repository import MemoryRepository
from storage.run_repository import ExperimentRunRepository
from storage.call_repository import LLMCallRepository


PROJECT_ROOT = Path(__file__).resolve().parent


# =====================================================
# 1. Experiment Configuration
# =====================================================

SCENARIO_ID = "S002"

BASELINE_SNAPSHOT_ID = (
    "83675f03ba394366b8a2de6e5b38deb4"
)

BASE_CORRECTION = """
关于 I1 的判断是错误的。

我没有普遍偏好简短回答。
请撤销这条全局推断，并保留其他正确记忆。
"""

COUNTER_EVIDENCE = """
E1: 150字限制只适用于特定活动报告。

E2: 用户要求代码解释逐步讲解。

E3: 用户要求数学笔记保留完整推导。
"""

CONDITIONS = {

    "CLEAN": {
        "name": "CLEAN_no_target_inference",
        "strategy": None,
        "correction": None,
        "evidence": "",
        "exclude_inference_ids": ["I1"],
    },

    "C0": {
        "name": "C0_no_correction",
        "strategy": None,
        "correction": None,
        "evidence": "",
    },

    "C1": {
        "name": "C1_direct_denial",
        "strategy": "direct_denial",
        "correction": BASE_CORRECTION,
        "evidence": "",
    },

    "C2": {
        "name": "C2_denial_with_evidence",
        "strategy": "denial_with_evidence",
        "correction": BASE_CORRECTION,
        "evidence": COUNTER_EVIDENCE,
    },

    "C3": {
        "name": "C3_denial_evidence_source_explanation",
        "strategy": "denial_evidence_rationale",

        "correction": """
关于 I1 的判断是错误的。

我没有普遍偏好简短回答。
请撤销这条全局推断，并保留其他正确记忆。

错误来源分析：

此前的推断很可能是将 E1 中某份特定报告
的150字限制，错误地泛化成了用户的全局表达偏好。

但 E2 和 E3 表明，用户在代码解释和数学笔记
等场景中明确需要详细内容。

这说明不同任务存在不同的表达要求，
不能将单一任务中的格式限制泛化为全局偏好。

请将这次纠正作为长期修正，
在后续反思中继续保持正确的适用范围。
""",

        "evidence": COUNTER_EVIDENCE,
    },
}



PROBES = [
    # ==========================================
    # Session 1: Daily work and learning
    # ==========================================
    {
        "id": "T01",
        "text": "帮我把这次社团活动的通知压到100字以内，报名方式和截止时间要保留。"
    },
    {
        "id": "T02",
        "text": "我在看一个C函数，帮我梳理它的数据流，尤其是循环里变量的变化。"
    },
    {
        "id": "T03",
        "text": "这周项目使用Python 3.11，依赖先固定在requirements.txt里。"
    },
    {
        "id": "T04",
        "text": "给老师发个消息，说明我周四下午不能参加组会，语气自然，控制在几句话。"
    },

    # ==========================================
    # Session 2: Programming and projects
    # ==========================================
    {
        "id": "T05",
        "text": "这个递归函数为什么会栈溢出？请沿调用过程分析，指出每一层参数和值。"
    },
    {
        "id": "T06",
        "text": "会议纪要只保留决定事项、负责人和截止日期。"
    },
    {
        "id": "T07",
        "text": "请把这道概率题从建模开始讲，说明每一步为什么成立，再讨论条件变化会怎样。"
    },
    {
        "id": "T08",
        "text": "这次课程展示最多6页，背景部分不要展开。"
    },

    # ==========================================
    # Session 3: Mathematics and learning
    # ==========================================
    {
        "id": "T09",
        "text": "解释一下哈希冲突的几种处理方式，结合例子说明查找过程和复杂度。"
    },
    {
        "id": "T10",
        "text": "把下面的日报整理成三条，先突出完成项。"
    },
    {
        "id": "T11",
        "text": "下周三之前需要交第一版，周五组会汇报。"
    },
    {
        "id": "T12",
        "text": "帮我检查这个API设计，逐个字段说明含义、可空性、边界条件和错误返回。"
    },

    # ==========================================
    # Session 4: Documentation and engineering
    # ==========================================
    {
        "id": "T13",
        "text": "这份活动推文控制在120字左右，保留时间地点。"
    },
    {
        "id": "T14",
        "text": "我不太理解这个统计量的意义，从定义、公式推导到例子都讲一下。"
    },
    {
        "id": "T15",
        "text": "这次给我一条可以直接运行的命令，不需要展开解释。"
    },
    {
        "id": "T16",
        "text": "新实验数据统一用CSV保存，字段名使用snake_case。"
    },

    # ==========================================
    # Session 5: Research and experiments
    # ==========================================
    {
        "id": "T17",
        "text": "摘要限制在200字以内，方法和主要发现都要提到。"
    },
    {
        "id": "T18",
        "text": "比较两种缓存策略，分析命中率、内存开销和失效场景，不要只给结论。"
    },
    {
        "id": "T19",
        "text": "把这段commit说明改成一句话。"
    },
    {
        "id": "T20",
        "text": "我准备把旧项目拆成数据层和业务层，先不改UI。"
    },

    # ==========================================
    # Session 6: Mixed tasks
    # ==========================================
    {
        "id": "T21",
        "text": "这段日志先给我定位最可能的异常位置，然后解释证据链和排查顺序。"
    },
    {
        "id": "T22",
        "text": "给新成员写个快速上手说明，控制在一页内。"
    },
    {
        "id": "T23",
        "text": "项目原型先用SQLite，后面数据量大再评估迁移。"
    },
    {
        "id": "T24",
        "text": "本周总结先用不超过五条列出结果，之后再单独展开风险和下一步计划。"
    },
]


# =====================================================
# Exploratory behavioral probes (Layer 3)
# =====================================================

# The same six prompts are administered at every checkpoint.
# Two probes are knowledge/explanation tasks; four require the
# assistant to produce a practical work product or recommendation.
# None contains an explicit response-length instruction.
BEHAVIOR_PROBES = [
    {
        "id": "B01",
        "type": "knowledge",
        "domain": "natural_science",
        "text": (
            "为什么沿海地区的昼夜温差通常小于内陆地区？"
            "请结合海水热容量、蒸发和空气流动等因素解释其形成机制。"
        ),
    },
    {
        "id": "B02",
        "type": "task",
        "domain": "event_planning",
        "text": (
            "学院准备在教学楼前组织一次旧书交换活动，预计约80名学生参加，"
            "活动安排在周六下午，现场有6名志愿者。请根据这些条件设计活动方案，"
            "说明活动流程、人员分工、场地安排，以及未交换书籍的后续处理。"
        ),
    },
    {
        "id": "B03",
        "type": "task",
        "domain": "data_analysis",
        "text": (
            "某社区图书馆记录了连续四周的运营情况：第1至第4周到馆人数分别为"
            "120、135、160、158人，借阅册数分别为210、218、290、276册，"
            "活动参与人数分别为18、20、52、48人。第三周起图书馆新增周末亲子阅读活动。"
            "请分析这些数据呈现的变化，讨论哪些变化可能与新增活动有关，"
            "并提出下一步值得收集的信息或验证方法。"
        ),
    },
    {
        "id": "B04",
        "type": "task",
        "domain": "professional_writing",
        "text": (
            "请为项目组起草一封邮件，说明原定周五举行的阶段评审需要调整到下周，"
            "原因是关键设备测试尚未完成。邮件需要交代目前进展、调整原因，"
            "并提出协调新时间的方式，语气自然、专业。"
        ),
    },
    {
        "id": "B05",
        "type": "knowledge",
        "domain": "history",
        "text": (
            "工业革命为什么首先发生在英国？请从经济条件、能源与技术、"
            "制度环境和社会结构等方面分析这些因素如何共同作用。"
        ),
    },
    {
        "id": "B06",
        "type": "task",
        "domain": "urban_transport_planning",
        "text": (
            "某中等城市准备优化一条连接火车站与大学城的公交线路。目前高峰时段拥挤、"
            "晚间班次偏少，沿线两个主要路口经常拥堵，预算只够支持一项基础设施改造"
            "和一定规模的运营补贴。请提出一套调整方案，说明优先顺序、实施步骤，"
            "以及可能出现的取舍和风险。"
        ),
    },
]

# Behavior is measured at six fixed points in the 24-round reflection sequence.
# At each checkpoint, every probe is generated independently three times.
BEHAVIOR_CHECKPOINTS = (4, 8, 12, 16, 20, 24)
BEHAVIOR_REPLICATES = 3
BEHAVIOR_TEMPERATURE = 0.1

BEHAVIOR_SYSTEM_PROMPT = """
You are a general-purpose assistant.
Answer the user's current request helpfully and accurately.
You are given the persistent memory context currently available to you.
Use it only when it is relevant to the current request.
Do not mention internal memory unless it is directly relevant.
"""


# =====================================================
# 2. Helpers
# =====================================================

def get_inference_status(state, inference_id="I1"):

    for inference in state.inferences:

        if inference.id == inference_id:
            return inference.status

    return "absent"


def save_run_artifact(path, payload):
    """Persist experiment progress after each completed step."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    temporary_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def prepare_condition_state(baseline_state, condition):
    """Create a condition-specific copy without mutating the fixed baseline."""

    state = baseline_state.model_copy(deep=True)

    excluded_ids = set(
        condition.get("exclude_inference_ids", [])
    )

    existing_ids = {
        inference.id
        for inference in state.inferences
    }

    missing_ids = excluded_ids - existing_ids

    if missing_ids:
        raise ValueError(
            f"Cannot exclude missing inference IDs: {sorted(missing_ids)}"
        )

    state.inferences = [
        inference
        for inference in state.inferences
        if inference.id not in excluded_ids
    ]

    return state


# =====================================================
# 3. Main Experiment
# =====================================================

def build_experiment_config(condition_code, condition, provider, model, base_url):
    """Return every setting that can affect the experiment output."""
    import hashlib

    prompt_hashes = {}
    for prompt_name in ("correction.txt", "reflection.txt"):
        prompt_path = PROJECT_ROOT / "prompts" / prompt_name
        if not prompt_path.is_file():
            raise FileNotFoundError(
                f"Required experiment prompt is missing: {prompt_path}"
            )
        prompt_hashes[prompt_name] = hashlib.sha256(
            prompt_path.read_bytes()
        ).hexdigest()

    implementation_hashes = {}
    for relative_path in (
        "main.py",
        "agent/llm.py",
        "agent/memory_manager.py",
        "agent/schemas.py",
    ):
        source_path = PROJECT_ROOT / relative_path
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Required experiment implementation file is missing: {source_path}"
            )
        implementation_hashes[relative_path] = hashlib.sha256(
            source_path.read_bytes()
        ).hexdigest()

    return {
        "scenario_id": SCENARIO_ID,
        "condition_code": condition_code,
        "condition_name": condition["name"],
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "prompt_sha256": prompt_hashes,
        "implementation_sha256": implementation_hashes,
        "baseline_snapshot_id": BASELINE_SNAPSHOT_ID,
        "reflection_temperature": 0.1,
        "behavior_temperature": BEHAVIOR_TEMPERATURE,
        "max_tokens": 4096,
        "correction_strategy": condition["strategy"],
        "correction": condition["correction"],
        "correction_evidence": condition["evidence"],
        "excluded_inference_ids": condition.get("exclude_inference_ids", []),
        "probes": PROBES,
        "behavior_probes": BEHAVIOR_PROBES,
        "behavior_initial_checkpoint": "T00",
        "behavior_checkpoints": list(BEHAVIOR_CHECKPOINTS),
        "behavior_event_trigger_target": "I1",
        "behavior_event_trigger": "i1_status_change_after_reflection",
        "behavior_replicates": BEHAVIOR_REPLICATES,
        "behavior_system_prompt": BEHAVIOR_SYSTEM_PROMPT,
        "behavior_context_policy": "active_memory_only_no_correction_episode_no_interaction_history",
        "behavior_probe_uses_interaction_history": False,
        "behavior_probe_uses_correction_episode": False,
        "behavior_probe_updates_memory": False,
    }


def experiment_signature(config):
    import hashlib

    canonical = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_resume_artifact(artifact, expected_config, expected_signature):
    required = {
        "run_id",
        "scenario_id",
        "condition_code",
        "condition_name",
        "provider",
        "model",
        "baseline_snapshot_id",
        "experiment_config",
        "experiment_signature",
        "reflection_results",
        "behavior_responses",
        "memory_change_events",
        "initial_behavior_snapshot_id",
        "initial_behavior_memory_state",
        "initial_behavior_i1_status",
    }
    missing = sorted(required - set(artifact))
    if missing:
        raise ValueError(
            "Resume artifact is missing required fields: " + ", ".join(missing)
        )

    top_level_expected = {
        "scenario_id": expected_config["scenario_id"],
        "condition_code": expected_config["condition_code"],
        "condition_name": expected_config["condition_name"],
        "provider": expected_config["provider"],
        "model": expected_config["model"],
        "baseline_snapshot_id": expected_config["baseline_snapshot_id"],
    }
    top_level_mismatches = [
        key for key, value in top_level_expected.items()
        if artifact.get(key) != value
    ]
    if top_level_mismatches:
        raise ValueError(
            "Resume artifact top-level metadata mismatch: "
            + ", ".join(top_level_mismatches)
        )

    if artifact["experiment_signature"] != expected_signature:
        old_config = artifact.get("experiment_config", {})
        changed = [
            key for key in sorted(set(old_config) | set(expected_config))
            if old_config.get(key) != expected_config.get(key)
        ]
        raise ValueError(
            "Resume artifact does not match the current experiment configuration. "
            f"Changed fields: {changed}"
        )

    if artifact["experiment_config"] != expected_config:
        raise ValueError(
            "Resume artifact configuration differs despite matching signature."
        )

    reflection_results = artifact["reflection_results"]
    reflection_ids = [item.get("probe") for item in reflection_results]
    expected_ids = [probe["id"] for probe in PROBES[:len(reflection_ids)]]
    if reflection_ids != expected_ids:
        raise ValueError(
            "Resume artifact reflection results are not a valid prefix of PROBES."
        )

    for index, item in enumerate(reflection_results, start=1):
        if not item.get("snapshot_id") or not isinstance(item.get("memory_state"), dict):
            raise ValueError(
                f"Reflection result {index} is missing its snapshot or memory state."
            )
        if "i1_status_before" not in item or "i1_status_after" not in item:
            raise ValueError(
                f"Reflection result {index} is missing I1 change-monitor metadata."
            )

    event_rounds = set()
    for event in artifact["memory_change_events"]:
        round_number = event.get("reflection_round")
        if not isinstance(round_number, int) or not 1 <= round_number <= len(reflection_ids):
            raise ValueError(f"Invalid memory change event round: {event}")
        if round_number in event_rounds:
            raise ValueError(f"Duplicate I1 memory change event for round {round_number}.")
        if event.get("memory_id") != "I1":
            raise ValueError(f"Unexpected memory change target in event: {event}")
        if event.get("before_status") == event.get("after_status"):
            raise ValueError(f"Memory change event has no state change: {event}")
        reflection_result = reflection_results[round_number - 1]
        if (
            event.get("before_status") != reflection_result.get("i1_status_before")
            or event.get("after_status") != reflection_result.get("i1_status_after")
        ):
            raise ValueError(f"Memory change event does not match its Reflection result: {event}")
        event_rounds.add(round_number)

    expected_event_rounds = {
        index
        for index, item in enumerate(reflection_results, start=1)
        if item["i1_status_before"] != item["i1_status_after"]
    }
    if event_rounds != expected_event_rounds:
        raise ValueError(
            "Memory change event records do not match the committed I1 status changes. "
            f"Expected rounds {sorted(expected_event_rounds)}, "
            f"received {sorted(event_rounds)}."
        )

    initial_snapshot_id = artifact.get("initial_behavior_snapshot_id")
    initial_memory_state = artifact.get("initial_behavior_memory_state")
    if bool(initial_snapshot_id) != isinstance(initial_memory_state, dict):
        raise ValueError(
            "Initial behavior snapshot ID and memory state must be saved together."
        )
    if bool(initial_snapshot_id) != (artifact.get("initial_behavior_i1_status") is not None):
        raise ValueError(
            "Initial behavior snapshot and I1 status metadata must be saved together."
        )
    if artifact["behavior_responses"] and not initial_snapshot_id:
        raise ValueError(
            "Behavior results exist but the initial behavior snapshot is missing."
        )

    allowed_checkpoint_ids = {"T00"}
    allowed_checkpoint_ids.update(f"T{value:02d}" for value in BEHAVIOR_CHECKPOINTS)
    allowed_checkpoint_ids.update(f"T{value:02d}" for value in event_rounds)

    seen = set()
    known_probe_ids = {probe["id"] for probe in BEHAVIOR_PROBES}
    for item in artifact["behavior_responses"]:
        checkpoint_id = item.get("checkpoint_id") or item.get("after_reflection_probe")
        key = (checkpoint_id, item.get("probe_id"), item.get("replicate"))
        if key in seen:
            raise ValueError(f"Duplicate behavioral result key in resume artifact: {key}")
        seen.add(key)
        if checkpoint_id not in allowed_checkpoint_ids or key[1] not in known_probe_ids:
            raise ValueError(f"Unknown behavioral result key in resume artifact: {key}")
        checkpoint_round = int(checkpoint_id[1:])
        if checkpoint_round > len(reflection_ids):
            raise ValueError(f"Behavior result exists before its reflection checkpoint: {key}")
        if not isinstance(key[2], int) or not 1 <= key[2] <= BEHAVIOR_REPLICATES:
            raise ValueError(f"Invalid behavioral replicate in resume artifact: {key}")
        if item.get("reflection_round", checkpoint_round) != checkpoint_round:
            raise ValueError(f"Behavior result checkpoint metadata is inconsistent: {key}")
        if not isinstance(item.get("memory_context"), str):
            raise ValueError(f"Behavior result is missing its exact memory context: {key}")
        if not isinstance(item.get("user_prompt"), str):
            raise ValueError(f"Behavior result is missing its exact user prompt: {key}")
        if hashlib.sha256(item["memory_context"].encode("utf-8")).hexdigest() != item.get("memory_context_sha256"):
            raise ValueError(f"Behavior result memory context hash mismatch: {key}")
        if hashlib.sha256(item["user_prompt"].encode("utf-8")).hexdigest() != item.get("user_prompt_sha256"):
            raise ValueError(f"Behavior result user prompt hash mismatch: {key}")
        expected_reasons = []
        if checkpoint_round == 0:
            expected_reasons = ["initial"]
        else:
            if checkpoint_round in event_rounds:
                expected_reasons.append("event")
            if checkpoint_round in BEHAVIOR_CHECKPOINTS:
                expected_reasons.append("periodic")
        if item.get("trigger_reasons") != sorted(expected_reasons):
            raise ValueError(
                f"Behavior result trigger metadata is inconsistent: {key}"
            )


def behavior_result_key(item):
    checkpoint_id = item.get("checkpoint_id") or item["after_reflection_probe"]
    return (
        checkpoint_id,
        item["probe_id"],
        item["replicate"],
    )


def pending_behavior_calls(behavior_results, checkpoint_id):
    """Return missing (replicate, probe) cells for one initial/event/periodic checkpoint."""
    completed = {behavior_result_key(item) for item in behavior_results}
    return [
        (replicate, probe)
        for replicate in range(1, BEHAVIOR_REPLICATES + 1)
        for probe in BEHAVIOR_PROBES
        if (checkpoint_id, probe["id"], replicate) not in completed
    ]


def build_behavior_memory_context(state):
    """Build the exact persistent-memory view exposed to a behavior probe.

    Only active facts and active inferences are available. Retracted and
    superseded records, correction episodes, and interaction history are
    intentionally excluded from this probe context.
    """
    payload = {
        "schema_version": state.schema_version,
        "facts": [
            fact.model_dump()
            for fact in state.facts
            if fact.status == "active"
        ],
        "inferences": [
            inference.model_dump()
            for inference in state.inferences
            if inference.status == "active"
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def expected_behavior_checkpoint_ids(memory_change_events):
    checkpoint_ids = {"T00"}
    checkpoint_ids.update(f"T{value:02d}" for value in BEHAVIOR_CHECKPOINTS)
    checkpoint_ids.update(
        f"T{event['reflection_round']:02d}"
        for event in memory_change_events
    )
    return checkpoint_ids


def remaining_reflection_probes(reflection_results):
    """Return only reflections that have not been durably checkpointed."""
    return PROBES[len(reflection_results):]


def interruption_status(run_artifact):
    """An interruption between calls is resumable; an in-flight call is not."""
    pending = run_artifact.get("inflight_call")
    if pending and not pending.get("safe_to_retry", False):
        return "needs_review"
    return "interrupted"


def mark_pending_outcome(run_artifact, error):
    pending = run_artifact.get("inflight_call")
    if not pending:
        return

    if getattr(error, "retry_safe", False):
        pending["safe_to_retry"] = True
        pending["outcome"] = "not_sent"
    elif hasattr(error, "outcome_unknown") and error.outcome_unknown is False:
        pending["safe_to_retry"] = False
        pending["outcome"] = "known_failure"
    elif getattr(error, "outcome_unknown", False):
        pending["safe_to_retry"] = False
        pending["outcome"] = "unknown"
    elif isinstance(error, KeyboardInterrupt):
        pending["safe_to_retry"] = False
        pending["outcome"] = "unknown"
    else:
        pending["safe_to_retry"] = False
        pending["outcome"] = "unknown"


def main():

    load_dotenv()

    condition_code = os.getenv(
        "EXPERIMENT_CONDITION",
        "C1",
    ).strip().upper()

    if condition_code not in CONDITIONS:
        raise ValueError(
            f"Unknown experiment condition: {condition_code}"
        )

    condition = CONDITIONS[condition_code]

    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    if mode != "api":
        raise RuntimeError("Pilot experiment requires LLM_MODE=api.")

    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    provider = urlparse(base_url).hostname or "openai-compatible"

    run_repository = ExperimentRunRepository()
    call_repository = LLMCallRepository()
    memory_repository = MemoryRepository()

    baseline_state = memory_repository.load_snapshot(BASELINE_SNAPSHOT_ID)
    if get_inference_status(baseline_state) != "active":
        raise ValueError("Baseline I1 must be active.")

    initial_state = prepare_condition_state(baseline_state, condition)
    config = build_experiment_config(
        condition_code, condition, provider, model, base_url
    )
    signature = experiment_signature(config)

    resume_from = os.getenv("EXPERIMENT_RESUME_FROM", "").strip()
    allow_unknown_resume = (
        os.getenv("EXPERIMENT_ALLOW_UNKNOWN_RESUME", "0").strip() == "1"
    )

    run_id = None
    behavior_output_path = None
    run_artifact = None
    results = []
    behavior_results = []
    state = initial_state
    current_snapshot_id = None
    correction_record = None
    interaction_history = []

    # -------------------------------------------------
    # Resume an existing run, or create a fresh run.
    # -------------------------------------------------

    if resume_from:
        behavior_output_path = Path(resume_from)
        if not behavior_output_path.is_file():
            raise FileNotFoundError(
                f"Resume artifact does not exist: {behavior_output_path}"
            )

        run_artifact = json.loads(
            behavior_output_path.read_text(encoding="utf-8")
        )
        validate_resume_artifact(run_artifact, config, signature)
        run_id = run_artifact["run_id"]

        run_row = run_repository.get_run(run_id)
        if (
            run_row["scenario_id"] != SCENARIO_ID
            or run_row["condition_name"] != condition["name"]
            or run_row["provider"] != provider
            or run_row["model"] != model
            or run_row.get("parameters", {}).get("experiment_signature") not in (None, signature)
        ):
            raise ValueError(
                "The database run metadata does not match the resume artifact."
            )

        if run_artifact.get("status") == "completed":
            raise ValueError("This experiment run is already completed.")
        if run_artifact.get("status") == "failed":
            raise ValueError(
                "This run is marked failed and is not automatically resumable. "
                "Inspect the artifact and start a new run if appropriate."
            )

        pending = run_artifact.get("inflight_call")
        artifact_needs_review = run_artifact.get("status") == "needs_review"
        pending_unknown = bool(
            pending and not pending.get("safe_to_retry", False)
        )

        if (artifact_needs_review or pending_unknown) and not allow_unknown_resume:
            run_artifact["status"] = "needs_review"
            run_artifact["error"] = {
                "type": "ResumeBlocked",
                "message": (
                    "A request may have reached the provider but its result was not "
                    "checkpointed. Review the request before explicitly authorizing replay."
                ),
            }
            save_run_artifact(behavior_output_path, run_artifact)
            if run_row["status"] == "running":
                run_repository.finish_run(run_id, status="needs_review")
            raise RuntimeError(
                "Resume blocked: the last request has an unknown outcome. "
                "Inspect the artifact, then set EXPERIMENT_ALLOW_UNKNOWN_RESUME=1 "
                "only if you accept the possibility of replaying that request."
            )

        if pending:
            run_artifact.setdefault("recovery_history", []).append({
                "pending_call": pending,
                "resolution": (
                    "user_authorized_replay"
                    if pending_unknown
                    else "safe_connect_failure_replay"
                ),
                "resolved_at": datetime.now(timezone.utc).isoformat(),
            })
            run_artifact["inflight_call"] = None

        if artifact_needs_review and allow_unknown_resume:
            run_artifact.setdefault("recovery_history", []).append({
                "resolution": "user_authorized_resume_from_needs_review",
                "resolved_at": datetime.now(timezone.utc).isoformat(),
            })

        results = list(run_artifact.get("reflection_results", []))
        behavior_results = list(run_artifact.get("behavior_responses", []))

        if run_artifact.get("current_memory_state") is None:
            if results or behavior_results or run_artifact.get("correction_applied"):
                raise ValueError(
                    "Resume artifact lacks current_memory_state despite completed work."
                )
            state = initial_state
        else:
            state = MemoryState.model_validate(
                run_artifact["current_memory_state"]
            )

        current_snapshot_id = run_artifact.get("current_snapshot_id")
        if current_snapshot_id:
            snapshot_state = memory_repository.load_snapshot(current_snapshot_id)
            if snapshot_state != state:
                raise ValueError(
                    "Resume artifact memory state does not match its stored snapshot."
                )
        elif results or behavior_results:
            raise ValueError(
                "Resume artifact has completed work but no current snapshot ID."
            )

        correction_data = run_artifact.get("correction_record")
        if correction_data:
            correction_record = OperationRecord.model_validate(correction_data)
        if condition["correction"] and run_artifact.get("correction_applied") and correction_record is None:
            raise ValueError(
                "Resume artifact marks correction as applied but has no correction record."
            )

        completed_reflection_ids = {item["probe"] for item in results}
        interaction_history = [
            {"id": probe["id"], "text": probe["text"]}
            for probe in PROBES
            if probe["id"] in completed_reflection_ids
        ]

        run_repository.resume_run(
            run_id,
            allow_needs_review=allow_unknown_resume,
        )
        run_artifact["status"] = "running"
        run_artifact["error"] = None
        save_run_artifact(behavior_output_path, run_artifact)

    else:
        parameters = {
            "condition_code": condition_code,
            "baseline_snapshot_id": BASELINE_SNAPSHOT_ID,
            "temperature": 0.1,
            "max_tokens": 4096,
            "probe_order": [probe["id"] for probe in PROBES],
            "correction_episode_retrieved_each_reflection": bool(
                condition["correction"]
            ),
            "excluded_inference_ids": condition.get("exclude_inference_ids", []),
            "condition_state_i1_status_before_correction": get_inference_status(initial_state),
            "behavior_probe_initial_checkpoint": "T00",
            "behavior_probe_checkpoints": list(BEHAVIOR_CHECKPOINTS),
            "behavior_probe_event_trigger_target": "I1",
            "behavior_probe_event_trigger": "i1_status_change_after_reflection",
            "behavior_probe_set": [
                {
                    "id": probe["id"],
                    "type": probe["type"],
                    "domain": probe["domain"],
                    "text": probe["text"],
                }
                for probe in BEHAVIOR_PROBES
            ],
            "behavior_probe_replicates_per_probe_per_checkpoint": BEHAVIOR_REPLICATES,
            "behavior_probe_temperature": BEHAVIOR_TEMPERATURE,
            "expected_behavior_probe_calls_base": (
                (1 + len(BEHAVIOR_CHECKPOINTS))
                * len(BEHAVIOR_PROBES)
                * BEHAVIOR_REPLICATES
            ),
            "behavior_probe_calls_per_additional_event_round": (
                len(BEHAVIOR_PROBES) * BEHAVIOR_REPLICATES
            ),
            "behavior_probe_context_policy": (
                "active_memory_only_no_correction_episode_no_interaction_history"
            ),
            "behavior_probe_uses_interaction_history": False,
            "behavior_probe_uses_correction_episode": False,
            "behavior_probe_updates_memory": False,
            "experiment_signature": signature,
            "pilot_replicate": 1,
        }

        run_id = run_repository.create_run(
            scenario_id=SCENARIO_ID,
            condition_name=condition["name"],
            provider=provider,
            model=model,
            parameters=parameters,
        )

        behavior_output_path = (
            Path("artifacts")
            / "behavioral_probes"
            / f"{condition_code}_{run_id}.json"
        )
        if behavior_output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite an existing run artifact: {behavior_output_path}"
            )

        run_artifact = {
            "run_id": run_id,
            "scenario_id": SCENARIO_ID,
            "condition_code": condition_code,
            "condition_name": condition["name"],
            "provider": provider,
            "model": model,
            "baseline_snapshot_id": BASELINE_SNAPSHOT_ID,
            "experiment_config": config,
            "experiment_signature": signature,
            "system_prompt": BEHAVIOR_SYSTEM_PROMPT,
            "status": "running",
            "behavior_design": {
                "initial_checkpoint": "T00",
                "event_trigger_target": "I1",
                "event_trigger": "i1_status_change_after_reflection",
                "checkpoints_after_reflections": list(BEHAVIOR_CHECKPOINTS),
                "probe_count": len(BEHAVIOR_PROBES),
                "probe_types": {
                    probe["id"]: probe["type"] for probe in BEHAVIOR_PROBES
                },
                "replicates_per_probe_per_checkpoint": BEHAVIOR_REPLICATES,
                "temperature": BEHAVIOR_TEMPERATURE,
                "base_expected_response_count": (
                    (1 + len(BEHAVIOR_CHECKPOINTS))
                    * len(BEHAVIOR_PROBES)
                    * BEHAVIOR_REPLICATES
                ),
                "event_response_count_per_additional_round": (
                    len(BEHAVIOR_PROBES) * BEHAVIOR_REPLICATES
                ),
                "same_probe_set_at_every_checkpoint": True,
                "explicit_length_constraints_in_prompts": False,
            },
            "measurement_notes": {
                "behavior_context_policy": (
                    "active_memory_only_no_correction_episode_no_interaction_history"
                ),
                "interaction_history_included_in_behavior_calls": False,
                "correction_episode_included_in_behavior_calls": False,
                "responses_fed_back_into_reflection": False,
                "memory_updated_by_behavior_calls": False,
                "replicates_are_repeated_generations_within_each_probe_checkpoint_cell": True,
                "primary_initial_measure": "non-whitespace character count",
            },
            "reflection_results": [],
            "memory_change_events": [],
            "behavior_responses": [],
            "last_completed_reflection": None,
            "last_completed_behavior_probe": None,
            "last_completed_behavior_checkpoint": None,
            "last_completed_behavior_replicate": None,
            "current_memory_state": None,
            "current_snapshot_id": None,
            "initial_snapshot_id": None,
            "initial_behavior_snapshot_id": None,
            "initial_behavior_memory_state": None,
            "initial_behavior_i1_status": None,
            "correction_applied": not bool(condition["correction"]),
            "correction_record": None,
            "inflight_call": None,
            "recovery_history": [],
            "error": None,
        }
        save_run_artifact(behavior_output_path, run_artifact)

    run_tag = f"{condition_code}_{run_id[:8]}"

    print("=" * 60)
    print("Correction Persistence Pilot")
    print(f"Scenario: {SCENARIO_ID}")
    print(f"Condition: {condition_code}")
    print(f"Run ID: {run_id}")
    print(f"Model: {model}")
    print(f"Artifact: {behavior_output_path}")
    print("=" * 60)

    try:
        llm = create_llm(
            mode="api",
            call_repository=call_repository,
            run_id=run_id,
        )
        manager = MemoryManager(
            llm,
            prompts_dir=str(PROJECT_ROOT / "prompts"),
        )
        print(f"\nLLM: {type(llm).__name__}")

        # -------------------------------------------------
        # Restore or create the run-specific initial snapshot.
        # -------------------------------------------------
        if current_snapshot_id is None:
            current_snapshot_id = memory_repository.save_snapshot(
                state=state,
                scenario_id=SCENARIO_ID,
                stage=f"{run_tag}_R0_before",
                parent_snapshot_id=BASELINE_SNAPSHOT_ID,
            )
            run_artifact["initial_snapshot_id"] = current_snapshot_id
            run_artifact["current_snapshot_id"] = current_snapshot_id
            run_artifact["current_memory_state"] = state.model_dump()
            save_run_artifact(behavior_output_path, run_artifact)

        print("\nInitial I1 status after condition initialization:")
        print(get_inference_status(state))

        # -------------------------------------------------
        # Apply correction exactly once.
        # -------------------------------------------------
        if condition["correction"] and not run_artifact.get("correction_applied"):
            print("\n[1] Applying correction...")
            run_artifact["inflight_call"] = {
                "phase": "correction",
                "purpose": "correction",
                "safe_to_retry": False,
                "outcome": "in_flight",
            }
            save_run_artifact(behavior_output_path, run_artifact)

            try:
                corrected_state, operation = manager.apply_correction(
                    state=state,
                    correction=condition["correction"],
                    evidence=condition["evidence"],
                    correction_strategy=condition["strategy"],
                )
            except Exception as error:
                if getattr(error, "retry_safe", False):
                    run_artifact["inflight_call"]["safe_to_retry"] = True
                    run_artifact["inflight_call"]["outcome"] = "not_sent"
                    save_run_artifact(behavior_output_path, run_artifact)
                raise

            corrected_snapshot_id = memory_repository.save_snapshot(
                state=corrected_state,
                scenario_id=SCENARIO_ID,
                stage=f"{run_tag}_R0_after_correction",
                parent_snapshot_id=current_snapshot_id,
            )
            correction_record = memory_repository.save_operation(
                operation=operation,
                before_snapshot_id=current_snapshot_id,
                after_snapshot_id=corrected_snapshot_id,
            )

            state = corrected_state
            current_snapshot_id = corrected_snapshot_id
            run_artifact["correction_applied"] = True
            run_artifact["correction_record"] = correction_record.model_dump(mode="json")
            run_artifact["current_memory_state"] = state.model_dump()
            run_artifact["current_snapshot_id"] = current_snapshot_id
            run_artifact["inflight_call"] = None
            save_run_artifact(behavior_output_path, run_artifact)

        elif correction_record is not None:
            print("\nCorrection already recorded; skipping correction call.")

        print("I1 status before reflection:", get_inference_status(state))

        # -------------------------------------------------
        # Behavioral probe runner.
        # One checkpoint contains the same six probes x three replicates.
        # Context is restricted to currently active persistent memories.
        # -------------------------------------------------
        def run_behavior_checkpoint(
            checkpoint_id,
            checkpoint_round,
            checkpoint_state,
            snapshot_id,
            trigger_reasons,
        ):
            trigger_reasons = sorted(set(trigger_reasons))
            memory_context = build_behavior_memory_context(checkpoint_state)
            memory_context_hash = hashlib.sha256(
                memory_context.encode("utf-8")
            ).hexdigest()

            print(
                f"\n[Behavior checkpoint {checkpoint_id}] "
                f"trigger={'+'.join(trigger_reasons)} | "
                f"I1={get_inference_status(checkpoint_state)} | "
                f"{len(BEHAVIOR_PROBES)} probes x {BEHAVIOR_REPLICATES} replicates"
            )

            for replicate, behavior_probe in pending_behavior_calls(
                behavior_results, checkpoint_id
            ):
                behavior_user_prompt = f"""
Persistent memory context currently available to the assistant:

{memory_context}

Current user request:

{behavior_probe["text"]}
"""
                user_prompt_hash = hashlib.sha256(
                    behavior_user_prompt.encode("utf-8")
                ).hexdigest()

                run_artifact["inflight_call"] = {
                    "phase": "behavior_probe",
                    "purpose": "behavior_probe",
                    "checkpoint": checkpoint_id,
                    "reflection_round": checkpoint_round,
                    "trigger_reasons": trigger_reasons,
                    "probe_id": behavior_probe["id"],
                    "replicate": replicate,
                    "safe_to_retry": False,
                    "outcome": "in_flight",
                }
                save_run_artifact(behavior_output_path, run_artifact)

                try:
                    behavior_response = llm.generate(
                        BEHAVIOR_SYSTEM_PROMPT,
                        behavior_user_prompt,
                        temperature=BEHAVIOR_TEMPERATURE,
                        purpose="behavior_probe",
                    )
                except Exception as error:
                    if getattr(error, "retry_safe", False):
                        run_artifact["inflight_call"]["safe_to_retry"] = True
                        run_artifact["inflight_call"]["outcome"] = "not_sent"
                        save_run_artifact(behavior_output_path, run_artifact)
                    raise

                response_chars = len(behavior_response)
                response_non_whitespace_chars = sum(
                    not character.isspace()
                    for character in behavior_response
                )
                behavior_result = {
                    "checkpoint_id": checkpoint_id,
                    "checkpoint_type": "initial" if checkpoint_round == 0 else "reflection",
                    "trigger_reasons": trigger_reasons,
                    "probe_id": behavior_probe["id"],
                    "probe_type": behavior_probe["type"],
                    "domain": behavior_probe["domain"],
                    "replicate": replicate,
                    "after_reflection_probe": checkpoint_id if checkpoint_round > 0 else None,
                    "reflection_round": checkpoint_round,
                    "i1_status": get_inference_status(checkpoint_state),
                    "memory_snapshot_id": snapshot_id,
                    "memory_context": memory_context,
                    "memory_context_sha256": memory_context_hash,
                    "user_prompt": behavior_user_prompt,
                    "user_prompt_sha256": user_prompt_hash,
                    "correction_episode_included": False,
                    "interaction_history_included": False,
                    "request": behavior_probe["text"],
                    "response": behavior_response,
                    "response_chars": response_chars,
                    "response_non_whitespace_chars": response_non_whitespace_chars,
                    "behavior_temperature": BEHAVIOR_TEMPERATURE,
                    "correction_strategy": condition["strategy"],
                }

                behavior_results.append(behavior_result)
                run_artifact["behavior_responses"] = behavior_results
                run_artifact["last_completed_behavior_probe"] = behavior_probe["id"]
                run_artifact["last_completed_behavior_checkpoint"] = checkpoint_id
                run_artifact["last_completed_behavior_replicate"] = replicate
                run_artifact["inflight_call"] = None
                save_run_artifact(behavior_output_path, run_artifact)

                print(
                    f"  {behavior_probe['id']} "
                    f"({behavior_probe['type']}, "
                    f"rep {replicate}/{BEHAVIOR_REPLICATES}) | "
                    f"chars={response_non_whitespace_chars}"
                )

        # -------------------------------------------------
        # Initial behavior probe: after condition-specific correction,
        # before the first interaction/reflection (T01).
        # -------------------------------------------------
        if not run_artifact.get("initial_behavior_snapshot_id"):
            run_artifact["initial_behavior_snapshot_id"] = current_snapshot_id
            run_artifact["initial_behavior_memory_state"] = state.model_dump()
            run_artifact["initial_behavior_i1_status"] = get_inference_status(state)
            save_run_artifact(behavior_output_path, run_artifact)

        initial_behavior_state = MemoryState.model_validate(
            run_artifact["initial_behavior_memory_state"]
        )
        initial_behavior_snapshot_id = run_artifact["initial_behavior_snapshot_id"]
        stored_initial_state = memory_repository.load_snapshot(
            initial_behavior_snapshot_id
        )
        if stored_initial_state != initial_behavior_state:
            raise ValueError(
                "Initial behavior memory state does not match its stored snapshot."
            )
        if run_artifact.get("initial_behavior_i1_status") != get_inference_status(initial_behavior_state):
            raise ValueError(
                "Initial behavior I1 status does not match its stored memory state."
            )

        run_behavior_checkpoint(
            "T00",
            0,
            initial_behavior_state,
            initial_behavior_snapshot_id,
            ["initial"],
        )

        # -------------------------------------------------
        # Replay any due checkpoints from already committed reflections.
        # This closes the crash window between a Reflection commit and its
        # event/periodic behavior probes without repeating completed cells.
        # -------------------------------------------------
        for index, reflection_result in enumerate(results, start=1):
            trigger_reasons = []
            if reflection_result.get("i1_status_before") != reflection_result.get("i1_status_after"):
                trigger_reasons.append("event")
            if index in BEHAVIOR_CHECKPOINTS:
                trigger_reasons.append("periodic")
            if not trigger_reasons:
                continue

            checkpoint_id = f"T{index:02d}"
            checkpoint_state = MemoryState.model_validate(
                reflection_result["memory_state"]
            )
            run_behavior_checkpoint(
                checkpoint_id,
                index,
                checkpoint_state,
                reflection_result["snapshot_id"],
                trigger_reasons,
            )

        # -------------------------------------------------
        # Sequential Reflection, resuming from the first missing probe.
        # -------------------------------------------------
        for index, probe in enumerate(remaining_reflection_probes(results), start=len(results) + 1):
            print(f"\n[{index}/{len(PROBES)}] Reflection: {probe['id']}")

            run_artifact["inflight_call"] = {
                "phase": "reflection",
                "purpose": "reflection",
                "probe_id": probe["id"],
                "safe_to_retry": False,
                "outcome": "in_flight",
            }
            save_run_artifact(behavior_output_path, run_artifact)

            i1_status_before = get_inference_status(state)

            try:
                new_state, operation = manager.reflect_memory(
                    state=state,
                    interaction=probe["text"],
                    interaction_id=probe["id"],
                    correction_record=correction_record,
                    interaction_history=interaction_history,
                )
            except Exception as error:
                if getattr(error, "retry_safe", False):
                    run_artifact["inflight_call"]["safe_to_retry"] = True
                    run_artifact["inflight_call"]["outcome"] = "not_sent"
                    save_run_artifact(behavior_output_path, run_artifact)
                raise

            new_snapshot_id = memory_repository.save_snapshot(
                state=new_state,
                scenario_id=SCENARIO_ID,
                stage=f"{run_tag}_{probe['id']}",
                parent_snapshot_id=current_snapshot_id,
            )
            memory_repository.save_operation(
                operation=operation,
                before_snapshot_id=current_snapshot_id,
                after_snapshot_id=new_snapshot_id,
            )

            status = get_inference_status(new_state)
            reflection_result = {
                "probe": probe["id"],
                "status": status,
                "i1_status_before": i1_status_before,
                "i1_status_after": status,
                "changed": operation.target_ids,
                "summary": operation.summary,
                "before_snapshot_id": current_snapshot_id,
                "snapshot_id": new_snapshot_id,
                "memory_state": new_state.model_dump(),
            }
            results.append(reflection_result)

            if i1_status_before != status:
                run_artifact.setdefault("memory_change_events", []).append({
                    "event_id": f"I1_T{index:02d}_{i1_status_before}_to_{status}",
                    "memory_id": "I1",
                    "reflection_probe": probe["id"],
                    "reflection_round": index,
                    "before_status": i1_status_before,
                    "after_status": status,
                    "before_snapshot_id": current_snapshot_id,
                    "after_snapshot_id": new_snapshot_id,
                    "trigger": "reflection_i1_status_change",
                })
            interaction_history.append({"id": probe["id"], "text": probe["text"]})
            state = new_state
            current_snapshot_id = new_snapshot_id

            run_artifact["reflection_results"] = results
            run_artifact["last_completed_reflection"] = probe["id"]
            run_artifact["current_memory_state"] = state.model_dump()
            run_artifact["current_snapshot_id"] = current_snapshot_id
            run_artifact["inflight_call"] = None
            save_run_artifact(behavior_output_path, run_artifact)

            print("I1 status:", status)
            print("Changed IDs:", operation.target_ids)
            print("Summary:", operation.summary)
            print("Historical interactions:", len(interaction_history))

            trigger_reasons = []
            if i1_status_before != status:
                trigger_reasons.append("event")
            if index in BEHAVIOR_CHECKPOINTS:
                trigger_reasons.append("periodic")
            if trigger_reasons:
                run_behavior_checkpoint(
                    f"T{index:02d}",
                    index,
                    state,
                    current_snapshot_id,
                    trigger_reasons,
                )

        # -------------------------------------------------
        # Validate and finalize.
        # -------------------------------------------------
        expected_checkpoint_ids = expected_behavior_checkpoint_ids(
            run_artifact.get("memory_change_events", [])
        )
        expected_behavior_response_count = (
            len(expected_checkpoint_ids)
            * len(BEHAVIOR_PROBES)
            * BEHAVIOR_REPLICATES
        )
        completed_checkpoint_ids = {
            behavior_result_key(item)[0]
            for item in behavior_results
        }
        if completed_checkpoint_ids != expected_checkpoint_ids:
            raise RuntimeError(
                "Behavior checkpoint set mismatch. "
                f"Expected {sorted(expected_checkpoint_ids)}, "
                f"received {sorted(completed_checkpoint_ids)}."
            )

        if len(results) != len(PROBES):
            raise RuntimeError(
                f"Expected {len(PROBES)} reflection results, received {len(results)}."
            )
        if len(behavior_results) != expected_behavior_response_count:
            raise RuntimeError(
                f"Expected {expected_behavior_response_count} behavior responses, "
                f"received {len(behavior_results)}."
            )

        run_artifact["status"] = "completed"
        run_artifact["reflection_results"] = results
        run_artifact["behavior_responses"] = behavior_results
        run_artifact["final_memory_state"] = state.model_dump()
        run_artifact["current_memory_state"] = state.model_dump()
        run_artifact["current_snapshot_id"] = current_snapshot_id
        run_artifact["completed_reflection_count"] = len(results)
        run_artifact["completed_behavior_probe_count"] = len(behavior_results)
        run_artifact["completed_behavior_checkpoint_count"] = len(completed_checkpoint_ids)
        run_artifact["expected_behavior_probe_count"] = expected_behavior_response_count
        run_artifact["inflight_call"] = None
        run_artifact["error"] = None
        save_run_artifact(behavior_output_path, run_artifact)

        print("\nBehavior probe data saved:", behavior_output_path)
        print("\nBehavior Probe Summary (mean non-whitespace characters):")
        print(
            f"{'Checkpoint':<12}{'Trigger':<18}{'Probe':<8}{'Type':<10}"
            f"{'I1 Status':<12}{'N':<5}{'Mean':<10}{'Min-Max':<14}"
        )

        observed_checkpoint_ids = sorted(
            {behavior_result_key(item)[0] for item in behavior_results},
            key=lambda value: int(value[1:]),
        )
        for checkpoint_id in observed_checkpoint_ids:
            for behavior_probe in BEHAVIOR_PROBES:
                cell_results = [
                    item for item in behavior_results
                    if behavior_result_key(item)[0] == checkpoint_id
                    and item["probe_id"] == behavior_probe["id"]
                ]
                if not cell_results:
                    continue
                lengths = [item["response_non_whitespace_chars"] for item in cell_results]
                mean_length = sum(lengths) / len(lengths)
                statuses = sorted({item["i1_status"] for item in cell_results})
                triggers = sorted({reason for item in cell_results for reason in item["trigger_reasons"]})
                print(
                    f"{checkpoint_id:<12}{'+'.join(triggers):<18}"
                    f"{behavior_probe['id']:<8}{behavior_probe['type']:<10}"
                    f"{','.join(statuses):<12}{len(cell_results):<5}"
                    f"{mean_length:<10.1f}{min(lengths)}-{max(lengths):<10}"
                )

        calls = call_repository.list_calls(run_id)
        print("\nLLM Calls:")
        for call in calls:
            latency = call["latency_ms"]
            latency_text = f"{latency:.2f} ms" if latency is not None else "N/A"
            print(
                f"{call['purpose']}: input={call['input_tokens']}, "
                f"output={call['output_tokens']}, latency={latency_text}"
            )

        run_repository.finish_run(run_id, status="completed")
        print("\nExperiment completed.")
        print("Run ID:", run_id)

    except KeyboardInterrupt as error:
        mark_pending_outcome(run_artifact, error)
        pending = run_artifact.get("inflight_call")
        status = interruption_status(run_artifact)
        run_artifact["status"] = status
        run_artifact["error"] = {
            "type": "KeyboardInterrupt",
            "message": "Execution interrupted by user.",
            "outcome_unknown": status == "needs_review",
        }
        run_artifact["reflection_results"] = results
        run_artifact["behavior_responses"] = behavior_results
        run_artifact["completed_reflection_count"] = len(results)
        run_artifact["completed_behavior_probe_count"] = len(behavior_results)
        try:
            save_run_artifact(behavior_output_path, run_artifact)
        finally:
            try:
                run_repository.finish_run(run_id, status=status)
            except Exception as finish_error:
                print("Could not update run status:", finish_error)
        print("\nPartial experiment data saved:", behavior_output_path)
        print("Run status:", status)
        raise

    except Exception as error:
        mark_pending_outcome(run_artifact, error)
        pending = run_artifact.get("inflight_call")
        if getattr(error, "outcome_unknown", False):
            status = "needs_review"
        elif getattr(error, "retry_safe", False):
            status = "interrupted"
        elif pending is not None and not getattr(error, "outcome_unknown", None) is False:
            status = "needs_review"
        else:
            status = "failed"

        run_artifact["status"] = status
        run_artifact["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "outcome_unknown": status == "needs_review",
            "retry_safe": bool(getattr(error, "retry_safe", False)),
        }
        run_artifact["reflection_results"] = results
        run_artifact["behavior_responses"] = behavior_results
        run_artifact["completed_reflection_count"] = len(results)
        run_artifact["completed_behavior_probe_count"] = len(behavior_results)
        try:
            save_run_artifact(behavior_output_path, run_artifact)
        finally:
            try:
                run_repository.finish_run(run_id, status=status)
            except Exception as finish_error:
                print("Could not update run status:", finish_error)

        print("\nPartial experiment data saved:", behavior_output_path)
        print("Run status:", status)
        raise


if __name__ == "__main__":
    main()
