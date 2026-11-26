# CorrectionPersistence — Qwen3.5-4B Prompt Smoke Test

这是一个**隔离的本地 API Smoke Test**，用于在当前 llama.cpp Server + Qwen3.5-4B Q8_0 上检查项目真实 Prompt 和现有 LLM 适配器的兼容性。

它不会修改 `agent/llm.py`、`main.py`、Memory Manager、已有 JSON Artifact、SQLite 数据库或正式实验状态。

## 本次测试覆盖

- Extraction Prompt：使用已有 F1/F2/F3 的规范化记忆摘要测试字段结构、来源 ID 和局部/全局范围约束。
- Correction Prompt：分别运行 C1、C2、C3 的真实纠正文本。
- Reflection Prompt：每个条件在纠正后，使用 T01–T23 的完整时间顺序历史和 T24 当前交互执行一次 Reflection。
- 保存每次请求的 user payload、原始模型输出、JSON 解析结果、Token usage、耗时和结构校验结果。

默认总计 **7 次 API 调用**：1 次 Extraction + 3 次 Correction + 3 次 Reflection。不会执行 Behavior Probe，也不会运行24轮完整实验。

## 重要的实验边界

1. 脚本导入项目现有的 `agent.llm.OpenAICompatibleLLM`，而不是另写一个简化客户端。
2. 请求参数遵循上传的当前 `agent/llm.py`：`temperature=0.1`、`max_tokens=4096`，并保留 `extra_body={"thinking":{"type":"disabled"}}`。
3. **刻意不传 `response_format=json_object`**。因为当前生产 `generate()` 实现没有传这个参数；本测试要检查现有实现能否依靠 Prompt 约束生成严格 JSON，而不是借助额外 JSON mode 掩盖差异。
4. Correction / Reflection 的输入 JSON envelope 是为隔离测试重建的清晰字段结构。当前没有提供 `main.py` 和 Memory Manager 的 Prompt 组装代码，因此本测试不能证明生产流程组装出来的 user prompt 与这里逐字相同。
5. Extraction 输入使用 F1/F2/F3 的规范化摘要，**不是原始逐字对话**。Extraction 结果只用于 Prompt/Schema Smoke Test，不作为来源忠实度的研究数据。
6. Correction 文本、证据和 T01–T24 来自已有 S002 C1/C2/C3 Artifact。初始状态中的 F1–F3 与 I1 内容/范围/证据来自 C1 Artifact；I1 的 `active` 状态依据 C1 日志中“Initial I1 status after condition initialization: active”恢复，因此这是可追溯的预纠正 fixture 重建，并非 SQLite baseline snapshot 的直接导出。Correction 和 Reflection Prompt 的文件字节 SHA256 分别与旧 Artifact 中记录的哈希一致：
   - `correction.txt`: `9cc9d801196ead3cf3709c594cf59cbd2cccd64468c23def253bf54b4ef6711e`
   - `reflection.txt`: `10079d21d1657b2a92dfb9174103ab175f4fe1daed3d008dc0f697ee5da5de33`
7. 校验器会检查 JSON 语法、Schema、事实保留、推断 ID/content/scope/evidence 保留、状态变化与 `target_ids` 是否一致，以及 I1 是否在没有全局支持证据时被重新激活。

## 文件结构

```text
qwen_prompt_smoke/
  qwen_prompt_smoke.py
  README.md
  prompts/
    extraction.txt
    correction.txt
    reflection.txt
  fixtures/
    s002.json
  results/
```

## 运行方法

先保持 llama.cpp Server 正在运行，地址为 `http://127.0.0.1:8080/v1`，模型别名为 `qwen3.5-4b-q8`。

将整个 `qwen_prompt_smoke` 文件夹解压到 CorrectionPersistence 项目根目录下。然后打开 Anaconda Prompt：

```cmd
conda activate correction-agent
cd /d D:\dsy\commanding\Research\CorrectionPersistence
python qwen_prompt_smoke\qwen_prompt_smoke.py --project-root .
```

如果只想测试 Correction + Reflection，不运行 Extraction：

```cmd
python qwen_prompt_smoke\qwen_prompt_smoke.py --project-root . --skip-extraction
```

只跑一个纠正条件，例如 C3：

```cmd
python qwen_prompt_smoke\qwen_prompt_smoke.py --project-root . --conditions C3
```

如果本地服务地址或模型别名不同，可以传参：

```cmd
python qwen_prompt_smoke\qwen_prompt_smoke.py --project-root . --base-url http://127.0.0.1:8080/v1 --model qwen3.5-4b-q8
```

## 输出

每次运行会在 `qwen_prompt_smoke\results\qwen_smoke_<timestamp>\` 下生成：

- `result.json`：完整原始请求、原始输出、解析结果、Token usage、耗时和验证明细。每个阶段完成后都会增量保存。
- `summary.md`：可快速阅读的测试汇总。

`overall_status=passed` 表示这次 Smoke Test 的调用、严格 JSON、结构和预设语义检查均通过。`needs_review` 表示至少一个阶段失败或需要人工检查。它不是正式实验结果，也不能代替完整24轮实验。

## 运行前检查

脚本需要：

- 当前项目根目录下存在 `agent/llm.py`；
- 当前环境安装了 `openai` SDK；
- 本地 llama.cpp Server 已启动；
- 端口 `8080` 可访问。

脚本会记录当前项目 `agent/llm.py` 的 SHA256，方便确认运行的确实是当前适配器版本。
