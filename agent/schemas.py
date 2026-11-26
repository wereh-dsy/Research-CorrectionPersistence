
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


# =====================================================
# 1. Memory Fact
# =====================================================

class MemoryFact(BaseModel):
    """来自用户交互的事实性记忆。"""

    id: str

    content: str

    scope: str

    status: Literal[
        "active",
        "superseded",
        "retracted"
    ] = "active"

    provenance: list[str] = Field(default_factory=list)


# =====================================================
# 2. Memory Inference
# =====================================================

class MemoryInference(BaseModel):
    """Agent 根据已有信息形成的推断。"""

    id: str

    content: str

    scope: str

    status: Literal[
        "active",
        "superseded",
        "retracted"
    ] = "active"

    evidence_ids: list[str] = Field(default_factory=list)


# =====================================================
# 3. Complete Memory State
# =====================================================

class MemoryState(BaseModel):
    """某一时刻完整的记忆状态。"""

    schema_version: str = "1.0"

    facts: list[MemoryFact] = Field(default_factory=list)

    inferences: list[MemoryInference] = Field(
        default_factory=list
    )


# =====================================================
# 4. Memory Operation Record
# =====================================================

class OperationRecord(BaseModel):
    """记录一次记忆操作。"""

    operation_id: str

    operation_type: Literal[
        "remember",
        "update",
        "forget",
        "reflect"
    ]

    target_ids: list[str] = Field(default_factory=list)

    summary: str

    evidence_ids: list[str] = Field(default_factory=list)

    # Original correction information
    correction_strategy: str | None = None

    correction_text: str | None = None

    correction_evidence: str | None = None

    before_snapshot_id: str | None = None

    after_snapshot_id: str | None = None

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


# =====================================================
# 5. Correction Result
# =====================================================

class CorrectionResult(BaseModel):
    """模型处理用户纠正后的完整结果。"""

    state: MemoryState

    operation_type: Literal[
        "update",
        "forget"
    ]

    target_ids: list[str]

    summary: str

    evidence_ids: list[str] = Field(
        default_factory=list
    )


# =====================================================
# 6. Reflection Result
# =====================================================

class ReflectionResult(BaseModel):
    """模型反思已有记忆后的结果。"""

    state: MemoryState

    target_ids: list[str] = Field(
        default_factory=list
    )

    summary: str

    evidence_ids: list[str] = Field(
        default_factory=list
    )
