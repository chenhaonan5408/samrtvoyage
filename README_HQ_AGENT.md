# SmartVoyage 总部任务分配 Agent（启发式路由 + 规划 / ReAct + MySQL 记忆）

这个模块是 SmartVoyage 的**总部 Agent**，对外提供 A2A 1.0 服务端与轻量 HTTP 聊天网关，把用户的自然语言请求分配给天气、票务、旅行三个子 Agent，并把执行结果汇总成友好的回答。

核心特点：

- **先用规则快速分诊，不让 LLM 做路由**：`HeuristicRouter` 用关键词识别意图，并用依赖/先后表达判断复杂度。单领域或相互独立的多领域直接调用子 Agent，跳过规划；跨领域的条件、先后依赖任务才调用规划 LLM。
- **复杂任务用 ReAct 循环**：每个规划步骤由 LangChain `create_agent` 自行决定调用对应的 `delegate_to_*` 子代理工具，调用结果进入下一步；最后单独汇总。
- **全部记忆写入 MySQL**：最近 10 条消息、用户偏好、最近 20 个实体历史、任务上下文都在 MySQL 中；每次请求重新读取，服务重启自动恢复。
- **每次模型调用动态注入日期和记忆**：提示词包含今天/昨天/明天/后天，并带上当前会话的短期对话、用户偏好、实体历史与最近任务上下文。
- **同时提供浏览器友好的 HTTP 网关**：`hq_agent/http_server.py`（默认 `127.0.0.1:10004`）把 `/api/chat` 同步请求直接交给同一个 `HQAgentRuntime`，与 A2A 共用全部记忆和子 Agent 调度；前端聊天页通过这个网关接入。

## 调用链

```text
A2A 客户端（A2A 1.0 / JSON-RPC，带用户消息）
  └─ hq_agent/a2a_server.py  (127.0.0.1:10003)
       └─ hq_agent/a2a_executor.py  （context_id → session_id；metadata.user_id → user_id）
            └─ hq_agent/agent.py  HQAgentRuntime
                 ├─ HeuristicRouter（零 LLM 调用）
                 │    ├─ direct_single ──→ 一个子 Agent A2A，HQ 不复述、不再调 LLM
                 │    ├─ direct_multi  ──→ 多个子 Agent 并发调用，1 次 HQ 汇总
                 │    ├─ planned       ──→ 规划 LLM → 每步 LangChain ReAct → 1 次 HQ 汇总
                 │    └─ general       ──→ 总部直接回复能力介绍或引导
                 ├─ hq_agent/prompt.py（日期锚点 + 记忆 + 规划/执行/汇总提示词）
                 └─ hq_agent/subagent_client.py（A2A 调用天气/票务/旅行子 Agent）
       └─ hq_agent/memory.py  HQMemoryStore
             └─ MySQL：hq_short_term_messages / hq_user_preferences /
                       hq_entity_history / hq_task_contexts

前端聊天页（Vue 3，5173）
  └─ Vite `/api` 代理 → hq_agent/http_server.py（127.0.0.1:10004）
       └─ hq_agent/agent.py  HQAgentRuntime
```

子 Agent 与 MCP：

| 负责人 | A2A 地址 | 它依赖的 MCP |
| --- | --- | --- |
| 天气 | `http://127.0.0.1:9999` | 天气 MCP `http://127.0.0.1:8000/mcp` |
| 票务 | `http://127.0.0.1:10001` | 票务 MCP `http://127.0.0.1:8001/mcp` |
| 旅行 | `http://127.0.0.1:10002` | 出行 MCP `http://127.0.0.1:8002/mcp`（旅行团走 Milvus RAG） |

总部只做意图识别、规划、调度和汇总，不直接访问 MySQL 业务表或 Milvus；具体查询和模拟交易由子 Agent 调 MCP 完成。详细说明见
[天气 Agent](README_WEATHER_AGENT.md)、[票务 Agent](README_TICKET_AGENT.md)和[旅行 Agent](README_TRAVEL_AGENT.md)。

## 文件

| 文件 | 作用 |
| --- | --- |
| `hq_agent/routing.py` | `HeuristicRouter.analyze()`：关键词意图检测、依赖/先后判断、`direct_single` / `direct_multi` / `planned` / `general`、用上一轮任务补全短追问 |
| `hq_agent/prompt.py` | 日期上下文、记忆渲染、总部角色提示词、规划/步骤 ReAct/最终汇总消息构造 |
| `hq_agent/agent.py` | `HQAgentRuntime`：单/多意图分发、规划、逐步执行、ReAct 工具、结果压缩、汇总、记忆读写 |
| `hq_agent/memory.py` | `HQMemoryStore`：幂等建表、读快照、保存对白、偏好 upsert、实体历史、任务上下文、测试清理 |
| `hq_agent/memory_extractor.py` | 规则提取日期、城市、座位/舱位偏好；只记明确的长期偏好，单次查询和否定句不记 |
| `hq_agent/subagent_client.py` | 通过官方 `a2a-sdk` 客户端调用三个子 Agent，返回 `SubagentResponse` |
| `hq_agent/a2a_executor.py` | A2A `AgentExecutor`：`message/send` → `runtime.ainvoke()`；取 `metadata.user_id`；输出 `response` artifact |
| `hq_agent/a2a_server.py` | FastAPI 应用、Agent Card、JSON-RPC 路由与 `/health`，默认端口 **10003** |
| `hq_agent/http_server.py` | 前端 HTTP 网关：`GET /api/health`、`POST /api/chat`，直接调用 `HQAgentRuntime`，默认端口 **10004** |
| `sql/create_hq_agent_tables.sql` | HQ 四张表的幂等建表脚本（只 `CREATE TABLE IF NOT EXISTS`，不动旧表） |
| `tests/test_hq_agent.py`、`tests/test_hq_memory_integration.py`、`tests/test_hq_http_api.py` | 30 个离线单元测试 + 1 个真实 MySQL 集成测试 + 18 个 HTTP 接口测试 |

## 启发式路由

规则在 `hq_agent/routing.py`，**路由本身不调用 LLM**：

| 模式 | 触发条件 | HQ 层 LLM 使用 | 行为 |
| --- | --- | --- | --- |
| `direct_single` | 识别到一个领域 | **0 次** | 直接调用该子 Agent；子 Agent 自己负责追问缺的日期/城市等信息 |
| `direct_multi` | 多个领域，且没有依赖/先后表达 | 1 次 | 多个子 Agent 并发执行，再把各自结果汇总成一次回答 |
| `planned` | 多个领域，且命中“如果…就…、根据…、查完…再…、先…然后…”等条件/先后表达 | 规划 1 次（失败重试 1 次；仍失败用确定性 fallback）+ 各步 ReAct + 汇总 1 次 | 规划拆成最多 6 步，逐步执行并汇总 |
| `general` | 没识别到可执行领域 | 0 次 | 总部直接说明可做的事情/引导补充信息 |

- 领域包括天气、火车/高铁、机票、演出票、泛票务、租车、旅行团、旅游保险；票务和旅行仍由一个子 Agent 负责，但意图标签保留用于说明和规划提示。
- 纯规则路由是**快速启发式分诊**，不是语义理解模型；它可能漏掉不含关键词的说法。路由只决定“找谁、是否规划”，具体调用什么工具仍由子 Agent 的 LLM 决定。
- 像“那后天呢？”“换成上海”这类没有新领域关键词的短追问，会在存在上一轮任务且像追问时沿用上一轮主意图；“你好/谢谢”等闲聊不会误调用子 Agent。
- 依赖判断只用于“是否值得规划”：如“如果下雪就买保险”“先查航班再看有没有余票”会规划；“同时帮我查天气和门票”不会。

## 提示词与日期

提示词模板及构造器在 `hq_agent/prompt.py`：

- `build_temporal_context()` 每次调用按 `Asia/Shanghai` 的当前时间生成：
  `今天：yyyy-mm-dd（星期）`、`昨天`、`明天`、`后天`，并在提示词中明确相对日期以该锚点为准，不让模型凭记忆猜今天。
- `render_memory()` 把当前会话的最近对白、长期偏好、实体历史、上一任务摘要注入提示词。
- `HQ_ROLE_PROMPT` / `build_hq_system_prompt()`：总部身份、分派原则、不编造事实的要求。
- `PLANNER_INSTRUCTIONS` / `build_planner_messages()`：**只输出严格 JSON** `{"steps":[{"id":1,"agent":"weather|ticket|travel","task":"...","depends_on":[]}]}`；id 必须连续从 1 开始，最多 6 步，依赖只能指向更小 id。
- `build_step_messages()`：每一步是独立的 ReAct 执行器，只能处理当前步骤，不能提前完成后续步骤；最终一步才可给完整答复。执行器绑定的工具是 `delegate_to_<agent>`，由 LLM 根据步骤自行决定何时调用；若异常或模型不调用工具，则降级为直接 A2A 调用。
- `build_synthesis_messages()`：将所有步骤的**压缩结果**交给模型生成友好中文答复；压缩保留摘要、状态和错误，不把重复的 `trace`/工具原文全部塞回上下文。若某步骤失败，会如实说明，不把未完成说成完成。
- 短期记忆以当前会话为准；每次向子 Agent 委派时，总部也会把最近对话、偏好和实体附在请求中，支持“那后天呢”这类跨轮指代。

## MySQL 记忆

表定义在 `sql/create_hq_agent_tables.sql`。`HQMemoryStore` 首次使用时幂等建表，支持通过 `HQ_SHORT_TERM_LIMIT`、`HQ_ENTITY_HISTORY_LIMIT` 调整上限。

| 表 | 内容 | 隔离/保留规则 |
| --- | --- | --- |
| `hq_short_term_messages` | 用户/助手对白（role、content、created_at） | 按 `session_id`（即 A2A `context_id`）隔离；**最多最近 10 条消息**，即 5 轮（每轮 user+assistant 两条），超过后删除旧消息 |
| `hq_user_preferences` | 长期偏好 key/value（如 `seat_type=二等座`、`cabin_type=经济舱`），带来源文本 | 按 `(user_id, preference_key)` 唯一，新值覆盖旧值；**跨会话**保留，直到用户显式更新 |
| `hq_entity_history` | 日期、城市、座位类型等实体及出现次数 | 按 `session_id` 隔离；最多保留最近 **20 个不同实体**，同实体 `occurrences+1` 并更新 `last_seen_at` |
| `hq_task_contexts` | 用户请求、路由、意图、agents、plan、每步结果、状态、失败信息、最终回答 | 按 `session_id`；每次请求先建 running 记录，逐步保存进度；下一轮可读取上一任务辅助判断追问 |

要点：

- **偏好提取刻意保守**：只有“以后/一直/习惯/我都喜欢/记住……”等明确长期表达才写入；单次查询“帮我查二等座”、否定“我不喜欢二等座”等不写。当前规则提取的是日期/城市等实体和座位/舱位偏好；复杂自由文本偏好没有做成通用语义抽取。
- **每次请求从数据库读取**：`HQMemoryStore` 不缓存用户记忆快照，`HQMemoryStore()` 新实例即可读取已有数据。因此重启 HQ 进程（甚至换一个新的 store 实例）后，短期对话、偏好、任务上下文都能恢复。
- **A2A 会话标识**：A2A 的 `context_id` 被当成 `session_id`。多轮对话请复用同一个 `context_id`；新的 `context_id` 是新的短期/实体/任务会话，但同一 `user_id` 的长期偏好仍共享。
- **用户标识**：A2A 消息的 `metadata["user_id"]` 优先；未提供时用 `HQ_DEFAULT_USER_ID`（默认 `default`）。**不传 metadata 时所有调用都被视为同一个默认用户，会共享偏好**；接入多用户时请务必显式传 `user_id`。
- **清理接口**：`delete_session_memories(context_id)` 清理该会话的对话、实体、任务；`delete_user_preferences(user_id)` 只用于测试/显式清理，不随会话删除。

## 安装与配置

依赖沿用项目的 `requirements.txt`（LangChain 1.x / LangGraph / a2a-sdk 1.4.1 / httpx，以及读取本地 `.env` 的 `python-dotenv`）。需要可用的 MySQL（与项目现有配置一致）和三个子 Agent 服务。

首次运行时，先在项目根目录把 `.env.example` 复制为 `.env`，填入 DashScope、MySQL、和风天气等本地敏感配置。`.env` 已被 `.gitignore` 忽略，**不要提交**；`config.py` 启动时会自动读取 `.env`，且不会覆盖已有的系统环境变量。

```powershell
# 在项目根目录执行
Copy-Item .env.example .env
# 编辑 .env，填入真实值
python -m pip install -r requirements.txt
```

也可以继续只在当前终端设置 DashScope Key：

```powershell
$env:DASHSCOPE_API_KEY = [Environment]::GetEnvironmentVariable('DASHSCOPE_API_KEY','User')
```

`config.py` 另外从环境变量（或 `.env`）读取 `DASHSCOPE_API_KEY`、`MYSQL_HOST`、`MYSQL_USER`、`MYSQL_PASSWORD`、`MYSQL_DATABASE`、`WEATHER_API_KEY`，模板见 `.env.example`。下面仅列出 HQ / HTTP 网关自身可选的环境变量。

环境变量：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `HQ_AGENT_HOST` | `127.0.0.1` | A2A 监听地址 |
| `HQ_AGENT_PORT` | `10003` | A2A 端口；本机 10000 被其他进程占用，所以采用 10003 |
| `HQ_AGENT_PUBLIC_URL` | 由 host/port 推导 | 写进 Agent Card 的对外访问地址（监听 `0.0.0.0` 时默认卡片仍发布为 `127.0.0.1`，跨机访问需要显式设置） |
| `HQ_WEATHER_AGENT_URL` | `http://127.0.0.1:9999` | 天气子 Agent A2A 根地址 |
| `HQ_TICKET_AGENT_URL` | `http://127.0.0.1:10001` | 票务子 Agent A2A 根地址 |
| `HQ_TRAVEL_AGENT_URL` | `http://127.0.0.1:10002` | 旅行子 Agent A2A 根地址 |
| `HQ_SUBAGENT_TIMEOUT` | `120` | 调用单个子 Agent 的超时秒数 |
| `HQ_DEFAULT_USER_ID` | `default` | A2A 消息未带 `metadata.user_id` 时使用的用户标识 |
| `HQ_SHORT_TERM_LIMIT` | `10` | 每会话最多保留的消息条数 |
| `HQ_ENTITY_HISTORY_LIMIT` | `20` | 每会话最多保留的实体数 |
| `HQ_HTTP_HOST` | `127.0.0.1` | HTTP 聊天网关监听地址 |
| `HQ_HTTP_PORT` | `10004` | HTTP 聊天网关端口；不要和 A2A 的 10003 混用 |
| `HQ_HTTP_CORS_ORIGINS` | 本机 `5173`/`4173` 的 `localhost` 与 `127.0.0.1` 四个来源 | 允许的浏览器来源，逗号分隔；设为空字符串可关闭 CORS |

## 启动

先确保 MySQL、Milvus（旅行子 Agent 用）以及三个 MCP/子 Agent 已启动。各子 Agent 的启动命令见对应 README。然后在项目根目录启动 HQ：

```powershell
python -u -X utf8 -m hq_agent.a2a_server
```

默认地址：

| 用途 | 地址 |
| --- | --- |
| A2A Agent Card | `http://127.0.0.1:10003/.well-known/agent-card.json` |
| A2A JSON-RPC | `http://127.0.0.1:10003/a2a/jsonrpc` |
| 健康检查 | `http://127.0.0.1:10003/health` |

首次请求会自动执行幂等的 HQ 建表 SQL（也可先手动执行 `sql/create_hq_agent_tables.sql`）。`/health` 只反映 HQ 进程存活；如果子 Agent 或 LLM 不可用，单次请求会返回友好的失败状态。

## HTTP 聊天接口（供前端接入）

前端聊天页通过本网关与服务端通信，默认由 Vite 把 `/api` 代理到 `http://127.0.0.1:10004`。网关不经过 10003 的 A2A 协议层，而是直接 `await runtime.ainvoke(...)`，因此与 A2A 共用 HQ 的会话记忆、偏好记忆和子 Agent 调度；10003 的 A2A 服务保持不变。

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| `GET` | `/api/health` | 轻量探活，返回 `{"status":"ok","service":"smartvoyage-hq-http"}`；不调用 LLM 或数据库 |
| `POST` | `/api/chat` | 接收一轮消息，同步返回 HQ Agent 的完整文本回复 |

`POST /api/chat` 请求体：

```json
{
  "message": "明天北京天气怎么样？",
  "session_id": "my-session-001",
  "user_id": "my-user-001"
}
```

成功响应：

```json
{
  "reply": "HQ Agent 的最终回复",
  "session_id": "my-session-001",
  "user_id": "my-user-001"
}
```

- `message` 去除首尾空白后长度为 1–6000 字符；`session_id`、`user_id` 长度为 1–128 字符。
- 一个前端对话固定使用一个 `session_id`，追问复用它可以续接短期对话与实体历史；新建对话应生成新的 `session_id`。`user_id` 在同一浏览器中稳定复用，以共享长期偏好。
- 校验失败返回 FastAPI 的 422；`HQAgentError` 返回 503；其他未处理异常返回 500；HQ 返回空文本时返回 502。错误响应均为 `{"detail": "..."}`。
- `HQ_HTTP_CORS_ORIGINS` 决定允许跨源访问的浏览器来源，默认允许本机 `5173` 和 `4173`；允许的方法为 `GET`、`POST`、`OPTIONS`，只允许 `Content-Type` 请求头，不携带 Cookie 凭据。同源部署或使用 Vite 代理时无需额外配置。
- 网关默认未开鉴权，并信任请求体中的 `user_id`；只应监听本机，公网部署前需要认证、限流和反向代理。
- 当前是同步 JSON 响应，不提供 SSE/流式输出。

启动网关（与启动 HQ 一样先准备 `DASHSCOPE_API_KEY` 和三个子 Agent）：

```powershell
python -u -X utf8 -m hq_agent.http_server
```

在项目根目录快速调用：

```powershell
$body = @{
  message = "明天北京天气怎么样？"
  session_id = "demo-001"
  user_id = "demo-user"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:10004/api/chat" `
  -ContentType "application/json; charset=utf-8" -Body $body
```

前端的启动方式、代理设置和可配置项见 [frontend/README.md](frontend/README.md)。

## A2A 客户端调用示例

```python
import asyncio

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import new_text_message
from a2a.types import Role, SendMessageRequest

USER_ID = "demo-user"


async def main():
    async with httpx.AsyncClient(timeout=300) as http:
        card = await A2ACardResolver(
            http, base_url="http://127.0.0.1:10003"
        ).get_agent_card()
        client = await create_client(
            agent=card,
            client_config=ClientConfig(streaming=False, httpx_client=http),
        )

        context_id = None
        for question in (
            "我以后坐高铁都喜欢二等座。",
            "那帮我查明天北京到上海的高铁票。",
        ):
            message = new_text_message(
                question, role=Role.ROLE_USER, context_id=context_id
            )
            # 同一用户跨会话共享偏好；不传 user_id 则都按默认用户处理。
            message.metadata.update({"user_id": USER_ID})
            async for chunk in client.send_message(SendMessageRequest(message=message)):
                task = chunk.task
                context_id = task.context_id
                answer = "\n".join(
                    part.text
                    for artifact in task.artifacts
                    for part in artifact.parts
                    if part.text
                )
                if answer:
                    print(answer)
        await client.close()


asyncio.run(main())
```

- 非流式请求完成后 `task.status.state == 3`（`TASK_STATE_COMPLETED`），最终回答在 `task.artifacts` 的 `response` 产物里。
- 同一会话的多轮请求复用 `context_id`；新会话不传 `context_id` 即可。
- 如果需要对不同终端用户隔离偏好，请为每条消息设置 `message.metadata.update({"user_id": "..."})`。

## 行为边界与注意事项

- **总部不替子 Agent 查数据、不下单**：只调度，真实数据仍由天气/票务/出行子 Agent 调用 MCP 获取；预订/购买仍是子 Agent 的模拟交易。
- **启发式路由不是语义路由**：没有领域关键词的自然语言可能落入 `general`；这符合“省掉一次路由 LLM 调用”的取舍，后续可在不改变执行层的情况下扩展关键词规则。
- **规划可能失败**：规划 JSON 校验失败会重试一次，再失败则使用按顺序、带依赖的确定性 fallback；每步 ReAct 异常或模型未调用委派工具，会降级为直接调用子 Agent。不能保证任意复杂自然语言任务都 100% 成功。
- **短期窗口是消息条数**：10 条 = 5 轮（用户+助手各算一条）；实体上限 20 指不同实体数。
- **MySQL 是 HQ 业务记忆的唯一持久化来源**；A2A SDK 的 `InMemoryTaskStore` 仅保存协议层任务对象，不保存 HQ 业务记忆，不影响重启恢复。记忆在请求中同步读写，单进程 uvicorn 运行；若要高并发多实例，需要额外的连接/并发治理。
- **默认未开鉴权**：服务只监听 `127.0.0.1:10003`；对外暴露前请在网关增加认证/限流。当前用户标识信任客户端传入的 `metadata.user_id`，不适合直接暴露给不可信公网。
- 测试会真实写入 MySQL 的 HQ 表，但会用随机/专用测试用户并在 `finally` 中清理；清理只删对应会话/测试用户数据。

## 验证

```powershell
# HQ 离线单元测试 + 真实 MySQL 集成测试
python -X utf8 -m pytest -q tests/test_hq_agent.py tests/test_hq_memory_integration.py

# 全量测试
python -X utf8 -m pytest -q
```

本次实际验证（2026-12-29，HTTP 接入后）：

- **49 个 HQ 相关测试通过**（30 个离线测试 + 1 个真实 MySQL 集成测试 + 18 个 HTTP 接口测试）；全项目 **116 passed**。覆盖日期注入、记忆渲染、规则路由及依赖、规划 JSON 校验/fallback、单/多意图并发、ReAct 委派与降级、记忆失败友好回答、A2A 健康检查/card、10 条短期记忆裁剪、20 实体裁剪、偏好 upsert、任务上下文恢复、`metadata.user_id` 提取；HTTP 侧覆盖健康检查、请求校验、CORS、正常回复和 502/503/500 映射。
- **浏览器真实联调**：Edge 无头浏览器在桌面端（1440 × 1000）与移动端（390 × 844）通过 **40/40** 项检查，包括真实天气问答及同一 `session_id` 的上下文追问、“你好”通用问答、新对话切换、刷新恢复历史、接口中断的错误提示/离线状态、恢复后聚焦重连并重试成功。四个快捷问题经 `/api/chat` 均返回 200；其中“带爸妈去云南玩 6 天，预算 3500、轻松一点”返回了匹配的 YN001 云南旅游团演示行程。测试写入的记忆数据已清理。
- **真实 A2A 单轮 + 同上下文追问**：`明天北京天气怎么样？` → `那后天呢？`，状态均为 `TASK_STATE_COMPLETED`，分别返回北京 2026-12-30 / 12-31 的预报，证明 `context_id` 对应短期对话记忆。
- **用户的长期偏好持久化并跨重启恢复**：通过 A2A 发送“我以后坐高铁都喜欢二等座。”，MySQL 写入 `seat_type=二等座`；终止并重启 HQ 进程后，用同一用户的新会话请求高铁票成功返回，且新 store 快照能读出 `seat_type=二等座`（测试用户数据已清理）。离线测试还验证了 `_delegation_query()` 会把该偏好注入子 Agent 请求。
- **复杂规划 + ReAct 真实调用**：`先查明天北京天气，如果明天有雨或雪，就帮我查一份国内旅行意外险；如果不下雨下雪，就只告诉我天气，不用查保险。` 被识别为 `planned`（intents：weather + insurance），规划器生成 2 个有依赖的步骤；第一步通过 `delegate_to_weather` 得到无雨雪预报，第二步 travel 根据前一步结果判断无需查保险，最终回答正确且没有多查/多买，两个步骤状态均为 completed。
- 测试环境 warning：A2A SDK 废弃的 legacy tracing 提示、pytest 缓存目录权限提示；均不影响功能。
