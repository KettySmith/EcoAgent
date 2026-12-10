# LangGraph EcoAgent Template

## What it does


## Getting Started

EcoAgent/src$ python3 -m eco_agent.main

### Setup Model

The defaults values for `model` are shown below:

```yaml
model: deepseek-v4-flash
```

通过命令行选择模型（在 `EcoAgent/src` 下执行）：

```bash
python3 -m eco_agent.main --model deepseek-v4-pro-guan
```

也支持完整名称 `--model deepseek/deepseek-v4-pro-guan`。
命令行参数优先于 `MODEL` 环境变量；未传 `--model` 时沿用环境变量或默认模型。
启动时打印所选模型，推理日志的 `model` 字段也会记录它。
API 地址和密钥继续使用 `OPENAI_BASE_URL` 与 `OPENAI_API_KEY`。

评测入口已有 `--model` 参数，使用完整名称：

```bash
python3 -m eco_agent.table_eval --model deepseek/deepseek-v4-pro-guan
```


### 推理结果日志

默认自动将推理日志写入项目目录 `logs/inference-YYYYMMDD-HHMMSS-ffffff.jsonl`，无需修改启动命令。
文件名时间戳使用北京时间，精确到微秒，在模块加载时生成；同一进程内保持不变。
命令行运行、直接调用 `graph.ainvoke` / `graph.astream`、Studio 执行和
`table_eval` 中的数值推理均使用同一套节点日志。

每行是一次完整推理的 UTF-8 JSON 对象；同一次推理的所有节点事件封装在 `events` 数组中：

```json
{
  "event": "inference_end",
  "schema_version": 2,
  "run_id": "本次推理的唯一标识",
  "question": "用户问题",
  "model": "deepseek/deepseek-v4-pro-guan",
  "started_at": "2026-11-23T00:00:00+00:00",
  "timestamp": "2026-11-23T00:00:01+00:00",
  "duration_ms": 1000,
  "status": "completed",
  "node_sequence": ["rag_node", "router_node", "cot_node", "answer_node"],
  "reasoning_source": "cot",
  "reasoning_status": "validated",
  "answer_status": "validated",
  "answer_origin": "polished",
  "final_answer_node": "answer_node",
  "final_answer": "最终答案",
  "terminal_output": "查询优化完成\n最终答案：最终答案\n",
  "events": [
    {"event": "node_start", "node": "rag_node", "...": "节点信息"},
    {"event": "node_end", "node": "rag_node", "output": {}},
    {"event": "node_start", "node": "cot_node", "...": "节点信息"},
    {"event": "node_end", "node": "cot_node", "output": {"reasoning_result": {"source": "cot", "status": "validated", "decision": "passed", "answer": "已审查答案"}}},
    {"event": "node_start", "node": "answer_node", "...": "节点信息"},
    {"event": "node_end", "node": "answer_node", "output": {"final_answer": "最终答案"}}
  ]
}
```

示例为便于阅读展开显示，实际文件中每次推理占一行。
`events` 保留节点的 UTC 时间、问题、模型、耗时和完整输出，包括检索结果、
模型消息、工具参数、工具返回消息和 `tool_trace`（如有）。

中间事件暂存在图状态 `inference_log` 中，通过 `inference_run_id` 串联；
`cot_node` / `numerical_node` 使用 `terminal=False`，分支输出继续累计日志；
`answer_node` 返回 `final_answer` 时统一落盘，并清空暂存事件。
RAG 入口每次生成新 ID，数值评测也会自动生成 ID，并经过 `answer_node` 完成日志。
节点抛出异常或取消时，保存已收集事件、错误信息和堆栈，
`status` 分别为 `error` 或 `cancelled`，随后继续抛出原异常。
`status=completed` 只表示流程正常返回，不表示答案通过了验证。
顶层 `reasoning_source` / `reasoning_status` 标明分支及推理结果；`answer_status` 表示最终
回答的验证/完成状态，数值分支的证据、审查和重试统计汇总在 `numerical` 中。
`answer_origin` 区分 `polished`（采用润色）、`reasoning_result`（保留分支原文）、
`customer_fallback`（未完成时的客服说明）和 `missing_result`。
顶层 `final_answer` 始终来自本次结束节点，`final_answer_node` 标明该节点；
`reasoning_result.answer` 是分支原答案，`answer_draft` 是原始答案/内部诊断，
`answer_basis` 才是交给润色阶段的可靠表述，三者不会混为最终客服回复。
未捕获异常或取消时，不会从旧状态复制一个 `final_answer` 冒充本次结果。
`terminal_output` 保存本次推理的 Python 标准输出和标准错误文本（保留换行），
终端仍实时显示原内容。命令行入口会包含启动提示、节点执行提示、工具调用展示和最终答案，
在这些内容打印完毕后统一写入日志。直接调用图和数值评测时，捕获各节点内部的输出。
并发异步任务按各自的推理隔离捕获，不会混入其他任务的文本。

进程被强制终止时，尚未结束的推理不会落盘。已有旧格式日志不会自动转换。

单个文件达到 10 MiB 后轮转，最多保留 5 个备份。各进程使用独立文件，
进程内并发写入使用日志处理器的锁。日志目录已加入 `.gitignore`。

可通过环境变量（或现有启动流程加载的 `.env`）配置：

```bash
ECO_AGENT_LOG_DIR=/path/to/logs  # 默认：EcoAgent/logs
ECO_AGENT_LOG_ENABLED=false    # 默认：true；设为 false、0、no 或 off 可关闭
```

日志初始化或序列化失败会输出警告，推理仍继续执行。

### 回答节点

主图两条推理分支都进入 `answer_node → END`；表格评测也使用同一个回答节点。
分支通过 `reasoning_result` 提供 `source`、`status` 和 `answer`；为兼容已有调用，
分支暂时仍返回 `final_answer`，正式最终输出以 `answer_node` 的更新为准。

回答节点根据分支结果组织可靠的回答依据，再调用模型润色为自然的客服语言，
不重新检索、查询或计算。数值路径的 `validated` 答案以已通过审查的文本为依据；
`partial`、`budget_exhausted`、`error` 只提供未确认状态和必要说明，未验证的中间
计算数值不交给润色模型，也不展示给客户。完整诊断仍保留在 `answer_draft`、证据和日志中。

润色默认开启：先改写，再检查数字及单位标记是否变化，并调用模型检查事实、
比较方向、限定条件、不确定性和客服表达是否保留。模型检查不构成正确性保证；
拒绝或失败时回退到可信原文，未完成结果则回退到自然语言说明。
改写和一致性审查合计最多两次请求，共用默认20秒超时，不进行SDK自动重试。
CoT 草稿通过分支内语义审查后 `answer_status=validated`；旧的 `generated` 快照仍按 `unverified` 处理。润色不会提升原始答案的审查状态。

可使用 `Context(answer_polish_enabled=False)` 关闭模型润色，或配置
`answer_polish_timeout_seconds` 调整总超时；也支持环境变量
`ANSWER_POLISH_ENABLED=false` 和 `ANSWER_POLISH_TIMEOUT_SECONDS=20`。
回答节点返回 `answer`、`final_answer`、`answer_status`、最终 `AIMessage`，以及
`answer_draft` 和记录润色是否采用/回退的 `answer_polish`。

### 日志中的模型调用和回答来源

日志版本为 `schema_version=2`，保留既有 `events`、`final_answer`、`terminal_output` 等字段。
每个已接入的模型调用记录 `model_call_start` 及对应的 `model_call_end` /
`model_call_error`，使用 `call_id` 关联，并记录用途、尝试序号、输入、原始回复及耗时。
回复中包含模型提供的 token 用量和响应元数据；不会记录模型客户端对象或 API 密钥配置。
用途包括 `query_analysis`、`routing`、`semantic_reasoning`、`reasoning`、`sql_generation`、
`validation`、`answer_polish` 和 `answer_fidelity`。
顶层 `model_calls` 统计这些已记录的应用层请求；SDK 内部重试及向量嵌入请求不计为独立调用。

回答阶段额外记录 `answer_numeric_check`、`answer_fidelity_check` 和
`answer_polish_decision`；被拒绝的润色文本、审查的原始回复仍可在模型调用事件中查看。
`answer_polish_error` 保存润色异常；超时取消模型请求可能同时出现
`model_call_error.status=cancelled`，而主流程正常回退后仍是 `status=completed`。
关闭润色或无有效分支结果时记录决策，但不产生虚构的模型调用事件。

事件内容在产生时生成快照，避免后续消息追加改变此前日志。节点输出继续保留工具轨迹、
验证记录和原始结果。日志收集故障不改变模型返回值、重试策略或最终回答；
`ECO_AGENT_LOG_ENABLED=false` 可关闭这些记录。已有历史文件不会被自动转换。

工具执行单独记录 `tool_call_start`、`tool_call_end`、`tool_call_error` 和
`tool_call_blocked`，使用 `execution_id` 关联同一调用，`attempt` 标明自动重试。
`step_id` 对应模型发起的工具调用 ID，`phase` 区分普通执行、查表结构、重新生成SQL
和修复后执行。顶层 `tool_calls` 汇总实际尝试的成功、失败、取消及被拦截次数；
瞬时故障后成功的调用仍会保留之前失败的尝试。`numerical_validation` 事件保存
每轮候选答案的审查结论，`numerical_stopped` 说明异常/预算退出原因。


### 分支检查与补充检索

主图保持 `rag_node → router_node`。`cot_node` 内执行生成、语义审查与有限修复；
`numerical_node` 保留工具执行、SQL 修复、客观及语义审查。
两条路径共享 `branch_validation.py` 的问题一致性、证据忠实性、完整性及证据充分性标准，
但数值路径另外核对公式、工具记录、单位、时间及统计口径。
文档总结只允许材料内事实；开放分析必须区分证据与推断。

统一 `reasoning_result` 包含 `source/status/answer/decision/issues/retrieval_request`。
`decision` 为 `passed`、`needs_retrieval`、`incomplete`、`failed`。
内部审查的 `repair` 由分支自行处理；只有必需信息确实缺失才返回 `needs_retrieval`，
并提供 `missing_information/reason/query`。无效审查结构不能通过。

主图把 `needs_retrieval` 路由至 `supplemental_retrieval`，带原问题和具体缺口再次检索，
按内容去重并合并证据，保留来源元数据，随后返回原分支，不重新路由。
指定文档与来源限制随查询和审查传递；当前检索器没有独立的文档 ID 强制过滤接口，
来源符合性仍依赖返回的元数据和语义审查。
`Context.max_supplemental_retrievals` 默认 2，`retrieval_timeout_seconds` 默认 45 秒。
无新增内容、达到检索上限或检索异常时终止补查，交给 `answer_node` 给出受限回答。
内容去重只判断内容是否重复，新增内容是否相关、充分仍由分支审查。
补充检索的初始化放在线程中执行；同步检索仍在当前线程执行，不能保证被异步超时及时中断。

`Context.cot_retry_policy` 复用 `NumericalRetryPolicy` 配置格式，默认最多两次语义修复。
同一任务内两条分支各自累计模型/工具计数、修复次数及推理耗时；数值路径还累计
ReAct 轮数，补充检索后不会清零。检索等待由独立检索超时和轮数限制控制。
数值分支重新进入后重建临时表并重新核对工具证据，不复用已经释放的 SQLite 表。
日志增加 `cot_validation`、补查事件与顶层 `cot/retrieval_rounds/retrieval_history/retrieval_stop_reason`。
独立表格评测仍只使用传入的表格材料，不自动引入外部检索数据。

### 经济公式工具注册

`economy_tools.py` 通过显式的 `ECONOMY_TOOLS` 列表导出 50 个工具，
并与 `BASIC_TOOLS`、`SQL_TOOLS`、`SQLITE_TOOLS` 一起加入 `TOOLS`。
数值分支在所有表格来源下均可使用经济公式工具，数据库工具的来源限制保持原逻辑。
经济工具采用 `@tool` + `@structured_result`，异常进入原有失败分类、修复和日志机制。
已知的参数错误文本改为抛出异常，避免误记为成功计算；公式计算逻辑没有在本次全面修订。
NumPy、SciPy 和 statsmodels 已列入项目依赖；SciPy 与 statsmodels 在需要它们的工具内部导入。
现有已知实现问题（如 NumPy 数组的 `cummax()`、`np.irr` 的兼容性）仍需另行修复。

`tests/data/economy_tool_cases.json` 的 20 条用例可用于模型工具选择评测。
离线注册测试会执行真实工具并核对参考值，但模型选择行为使用模拟响应，
不能据此认定真实模型在所有问题中都会选择正确的经济工具。

### 批量保存20条经济问题的回答

在项目根目录 `EcoAgent` 下执行：

```bash
python eval/economy_eval.py
```

脚本读取 `tests/data/economy_tool_cases.json`，逐题调用真实完整主图
（RAG → Router → 推理分支 → answer_node，包含主图已有的补充检索），
不进行自动评分，也不把参考工具、参数、答案或预设检索材料传给模型。
默认使用项目配置的模型，API 配置沿用 `.env` / 环境变量。

先跑两题或指定模型与输出位置：

```bash
python eval/economy_eval.py --limit 2 --output eval/results/trial.json
python eval/economy_eval.py --model deepseek-v4-flash --output eval/results/economy_answers.json
```

可通过 `--input` 指定其他 JSON 文件（含 `cases` 列表，或直接是问题对象列表）。
默认输出到项目 `eval/results/economy-answers-时间戳.json`，每完成一题原子更新一次。
结果包含模型、完成数量，以及每题的 ID、问题、`final_answer`、回答状态、推理分支、
推理日志 ID、耗时和异常信息。`answered` 只表示返回了非空回答，包含智能体的
受限回答，不代表答案正确或审查通过；具体查看 `answer_status` 和正文。
单题异常不影响后续题目；`--timeout` 默认300秒，异步超时不能强制中断原有的同步 RAG 操作。
中途终止时已完成问题保留，`run_status=running` 表示该批任务没有正常结束。
指定已有 `--output` 文件会覆盖；脚本不做断点续跑。评测结果目录已加入 git 忽略列表。
