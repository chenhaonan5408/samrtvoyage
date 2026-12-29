# SmartVoyage 天气查询 Agent（LangChain + 天气 MCP + A2A）

这个模块把三件事合到一起：

1. **天气 MCP 客户端**：用 `langchain-mcp-adapters` 连接已有的天气 MCP 服务，发现 `query_weather` 工具并交给 LangChain 使用。
2. **LangChain 天气 Agent**：从 `config.py` 读取大模型配置，由 LLM 自己判断是否调用 `query_weather`、查询哪个城市；提示词每次调用时动态注入“今天”并推导昨天、明天、后天。
3. **A2A 协议服务端**：用 `a2a-sdk 1.4.1` 暴露标准的 Agent Card 和 A2A 1.0 JSON-RPC 接口；同一个 `context_id` 对应同一个 LangGraph 线程，因此“明天天气怎么样？”→“北京”的追问可以接上。

## 链路

```text
A2A 客户端（A2A 1.0 / JSON-RPC）
  └─ weather_agent/a2a_server.py  (127.0.0.1:9999)
       └─ weather_agent/a2a_executor.py
            └─ weather_agent/agent.py
                 ├─ LangChain create_agent + dynamic_prompt（注入当天日期）
                 ├─ LLM 自主选择工具（config.py 中的 deepseek-v4.1-flash）
                 └─ weather_agent/mcp_client.py
                      └─ MultiServerMCPClient（Streamable HTTP）
                           └─ 天气 MCP：127.0.0.1:8000/mcp
                                └─ query_weather → utils/weather_tool.py → MySQL / 天气数据
```

天气 MCP 是数据工具，A2A 是 Agent 对外的协议，Milvus 不在这条天气查询链路上。

同一架构还提供[票务 Agent](README_TICKET_AGENT.md)（票务 MCP，A2A `10001`）和
[旅行 Agent](README_TRAVEL_AGENT.md)（出行 MCP，A2A `10002`）。
需要统一入口时见[总部任务分配 Agent](README_HQ_AGENT.md)（启发式路由、复杂任务规划与 MySQL 持久化记忆，A2A `10003`）。

## 文件

| 文件 | 作用 |
| --- | --- |
| `weather_agent/prompt.py` | `WEATHER_AGENT_PROMPT_TEMPLATE` 与 `build_weather_system_prompt()`：注入今天/星期/昨天/明天/后天、当前可查城市和热门城市 |
| `weather_agent/mcp_client.py` | `WeatherMCPClient`：从天气 MCP 发现并缓存 LangChain 工具 `query_weather`，连接失败转换为可读错误且不缓存失败结果 |
| `weather_agent/agent.py` | `create_weather_chat_model()`、`build_weather_agent()`、`WeatherAgentRuntime`：LangChain Agent、日期中间件、会话记忆 |
| `weather_agent/a2a_executor.py` | `WeatherAgentExecutor`：把 A2A 请求转成一轮 Agent 对话，输出 artifact 或失败状态 |
| `weather_agent/a2a_server.py` | FastAPI 应用、Agent Card、A2A JSON-RPC 路由和 `/health` |
| `tests/test_weather_agent.py` | 不访问 LLM / MCP 网络的单元测试 |

## 提示词模板

模板在 `weather_agent/prompt.py` 的 `WEATHER_AGENT_PROMPT_TEMPLATE`。每次模型调用前，`dynamic_prompt` 中间件都会重新渲染以下锚点，而不是在进程启动时写死日期：

```text
今天：{today}（{weekday}，时区：{timezone}）
昨天：{yesterday}
明天：{tomorrow}
后天：{day_after_tomorrow}
```

模板的核心约束：

- “今天/明天/昨天/后天”一律以注入日期为锚点，不使用模型记忆中的日期。
- 缺少城市且用户没有要求推荐时，先反问“你想查询哪个城市？”并给出当前可查城市/热门城市；不猜城市、不调用工具。
- 用户明确要求“推荐热门城市”时，逐个城市调用 `query_weather` 后再对比。
- 天气事实必须来自工具返回的 `forecast`，按 `fx_date` 匹配目标日期；工具未提供的信息不编造。
- 当前工具只有今天起 30 天的预报，没有历史天气；用户问“昨天”时如实说明不能查询并拒绝编造。
- 是否调用工具、调用哪个城市由 LLM 根据用户意图决定；没有关键词路由或写死的城市判断。

当前可查城市与热门城市来自 `config.py` 的 `weather_city_codes`（北京、成都）。

## 安装与配置

```powershell
# 在项目根目录
python -m pip install -r requirements.txt

# 天气 MCP 与 A2A 进程都需要读取 LLM Embedding/对话密钥
$env:DASHSCOPE_API_KEY = [Environment]::GetEnvironmentVariable('DASHSCOPE_API_KEY','User')
```

首次运行也可以先在项目根目录把 `.env.example` 复制为 `.env`，填入 `DASHSCOPE_API_KEY`、`WEATHER_API_KEY`、`MYSQL_PASSWORD` 等本地敏感配置（`.env` 已被 `.gitignore` 忽略，不要提交）。`config.py` 会自动加载 `.env`；两种方式任选其一即可。

大模型地址、模型名和温度来自 `config.py`（`Config.base_url`、`model_name`、`temperature`）；API Key 和天气 API Key 从环境变量或 `.env` 读取（`Config.api_key`、`Config.weather_api_key`）。
`requirements.txt` 中已固定本次验证版本：`a2a-sdk[http-server]==1.4.1`、`fastapi==0.170.1`、
`langchain==1.7.1`、`langchain-openai==1.8.11`、`langchain-mcp-adapters==0.3.2`、`langgraph==1.3.6`。
`langchain-mcp-adapters 0.3.2` 要求 `mcp<2.0.0`，因此清单中 `mcp` 固定在 `>=1.24.0,<2.0.0`。

## 启动

先在项目根目录启动天气 MCP（如果尚未启动）：

```powershell
python -u -X utf8 -m mcp_serve.mcp_weather_server
```

再启动 A2A 服务端：

```powershell
python -u -X utf8 -m weather_agent.a2a_server
```

默认地址：

| 用途 | 地址 |
| --- | --- |
| A2A Agent Card | `http://127.0.0.1:9999/.well-known/agent-card.json` |
| A2A JSON-RPC | `http://127.0.0.1:9999/a2a/jsonrpc` |
| 健康检查 | `http://127.0.0.1:9999/health` |
| 天气 MCP（Streamable HTTP） | `http://127.0.0.1:8000/mcp` |

可覆盖的环境变量：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `WEATHER_AGENT_HOST` | `127.0.0.1` | A2A 监听地址；设为 `0.0.0.0` 时对外卡片默认仍使用 `127.0.0.1`，跨机器访问请同时设置 `WEATHER_AGENT_PUBLIC_URL` |
| `WEATHER_AGENT_PORT` | `9999` | A2A 监听端口 |
| `WEATHER_AGENT_PUBLIC_URL` | 由 host/port 推导 | 写进 Agent Card 的外部可访问地址 |
| `WEATHER_MCP_URL` | `http://127.0.0.1:8000/mcp` | 天气 MCP 的 Streamable HTTP 地址 |
| `WEATHER_MCP_TIMEOUT` | `20` | MCP 连接超时秒数 |
| `WEATHER_MCP_SSE_TIMEOUT` | `120` | MCP 读取超时秒数 |

## A2A 客户端调用示例

需要安装 `a2a-sdk`、`httpx`（已含在 `requirements.txt` 依赖中）：

```python
import asyncio
import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import new_text_message
from a2a.types import Role, SendMessageRequest


async def main():
    async with httpx.AsyncClient(timeout=240) as http:
        card = await A2ACardResolver(
            http, base_url="http://127.0.0.1:9999"
        ).get_agent_card()
        client = await create_client(
            agent=card,
            client_config=ClientConfig(streaming=False, httpx_client=http),
        )
        context_id = None
        for question in ("明天天气怎么样？", "北京"):
            message = new_text_message(
                question, role=Role.ROLE_USER, context_id=context_id
            )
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

- 第一条只问“明天天气怎么样？”时，Agent 会反问城市并列出北京、成都。
- 第二条在同一 `context_id` 下回复“北京”，Agent 通过 LangGraph `InMemorySaver` 接上上下文，给出北京 2026-12-30 的预报。
- 非流式请求返回的 task 状态为 `TASK_STATE_COMPLETED`，最终回答在 `task.artifacts` 的 `response` 产物中。
- 调用失败时 task 状态为失败，`task.status.message` 中有面向用户的中文错误说明。

## 行为说明与边界

- **日期由程序注入**：`build_weather_system_prompt()` 使用 `Asia/Shanghai` 的当前日期，测试传入 `2026-12-29` 会得到昨天 `2026-12-28`、明天 `2026-12-30`、后天 `2026-12-31`。
- **LLM 自主选工具**：`create_agent` 把 MCP 返回的 `query_weather` 工具绑定给模型；提示词只定义规则，不强制具体调用路径。
- **缺少城市会反问**：不会擅自猜测；用户说“推荐热门城市”才主动查询多个城市。
- **没有历史天气**：问“昨天”时明确说明数据不可用，不编造过去天气。
- **会话记忆仅在本进程内**：`InMemorySaver` 以 `thread_id = context_id` 保存多轮上下文。重启 A2A 服务会清空记忆；当前是单 worker 的 uvicorn 进程，若改用多 worker 或多实例部署，需要换成共享 checkpoint 存储或做会话粘滞。
- **默认只监听本机**：`127.0.0.1:9999` 未暴露到外网；如需远程访问，请设置 `WEATHER_AGENT_PUBLIC_URL` 并在网关侧增加认证/限流。

## 验证

```powershell
# 不访问外部服务的单元测试
python -X utf8 -m pytest tests/test_weather_agent.py -q
```

本次实际验证（2026-12-29）：

- 8 个单元测试通过；覆盖日期提示词、MCP 工具缓存/失败重试、A2A context 到 LangGraph thread 的映射、缺少 API Key 提示、Agent Card 和健康检查。
- 真实 LLM + 真实天气 MCP 调用通过：`明天北京天气怎么样？` 返回 2026-12-30 北京预报；缺城市时先反问，同上下文再回复“北京”能继续回答；“昨天成都天气怎么样？”如实说明无历史数据；“推荐热门城市的天气”能对比北京、成都。
- 官方 `a2a-sdk` 客户端真实请求通过：Agent Card 获取成功；非流式 `message/send` 返回 `TASK_STATE_COMPLETED` 和 `response` artifact；两轮请求的 `context_id` 相同，追问城市成功。

> 测试用真实日期为 2026-12-29，示例中的 2026-12-30 是当天语境下的“明天”。后续日期运行时会自动更新。
