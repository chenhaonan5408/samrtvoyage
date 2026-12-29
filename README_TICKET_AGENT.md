# SmartVoyage 票务 Agent（LangChain + 票务 MCP + A2A）

票务 Agent 复用天气 Agent 的分层结构，连接已有的**票务 MCP**，由
`config.py` 中的 LLM 自主选择 `query_tickets` / `book_ticket`，并通过标准
**A2A 1.0 JSON-RPC** 对外提供服务。

需要统一入口时见[总部任务分配 Agent](README_HQ_AGENT.md)（A2A `10003`）。

## 链路

```text
A2A 客户端（A2A 1.0 / JSON-RPC）
  └─ ticket_agent/a2a_server.py              (127.0.0.1:10001)
       └─ ticket_agent/a2a_executor.py
            └─ ticket_agent/agent.py
                 ├─ LangChain create_agent + dynamic_prompt（每次调用注入当天日期）
                 ├─ LLM 自主选择 query_tickets 或 book_ticket
                 └─ ticket_agent/mcp_client.py
                      └─ MultiServerMCPClient（Streamable HTTP）
                           └─ 票务 MCP：127.0.0.1:8001/mcp
                                └─ utils/ticket_tool.py → MySQL
```

## 文件

| 文件 | 作用 |
| --- | --- |
| `ticket_agent/prompt.py` | `build_ticket_system_prompt()`：注入今天/星期/昨天/明天/后天，约束日期换算、缺字段反问和预订确认 |
| `ticket_agent/mcp_client.py` | `TicketMCPClient`：发现并缓存 `query_tickets`、`book_ticket`；连接失败转成可读错误且不缓存失败结果 |
| `ticket_agent/agent.py` | `create_ticket_chat_model()`、`build_ticket_agent()`、`TicketAgentRuntime`：日期中间件、LangGraph `InMemorySaver` 会话记忆 |
| `ticket_agent/a2a_executor.py` | `TicketAgentExecutor`：把 A2A 请求转成一轮 Agent 对话，输出最终 response artifact |
| `ticket_agent/a2a_server.py` | FastAPI、Agent Card、A2A JSON-RPC 路由、`/health` |
| `tests/test_ticket_agent.py` | 不访问 LLM / MCP 网络的 8 个单元测试 |

## 提示词模板

模板在 `ticket_agent/prompt.py` 的 `TICKET_AGENT_PROMPT_TEMPLATE`。
`dynamic_prompt` 中间件在**每次模型调用时**重新渲染：

```text
今天：{today}（{weekday}，时区：{timezone}）
昨天：{yesterday}
明天：{tomorrow}
后天：{day_after_tomorrow}
```

关键约束：

- “今天/明天/昨天/后天”等相对日期一律按注入锚点转换为具体 `YYYY-MM-DD`，不使用模型记忆日期。
- 火车/高铁查询缺出发城市或到达城市时，只反问缺少的那个城市，不猜测也不调用工具。
- 航班、火车/高铁、演唱会分别映射到 `ticket_type=flight`、`train`、`concert`；演唱会使用城市、艺人和演出日期，不要求到达城市。
- 价格、余票、车次等事实只来自 `query_tickets`，没有结果时如实说明。
- 用户只是说“想预订”时，先查票并确认车次/舱位或席位、人数、乘客姓名、证件号码；只有用户明确确认后才调用 `book_ticket`。该工具会写 `ticket_orders` 并扣减余票，和另外两个 Agent 的模拟交易不同。
- 返回给用户时不展示完整证件号码。

## 安装与配置

```powershell
# 项目根目录
python -m pip install -r requirements.txt

$env:DASHSCOPE_API_KEY = [Environment]::GetEnvironmentVariable('DASHSCOPE_API_KEY','User')
```

大模型配置仍来自 `config.py` 的 `base_url`、`model_name`、`temperature`、
`api_key`（`DASHSCOPE_API_KEY`）。票务 Agent 复用天气 Agent 已安装的
`langchain==1.7.1`、`langchain-openai==1.8.11`、`langchain-mcp-adapters==0.3.2`、
`langgraph==1.3.6`、`a2a-sdk[http-server]==1.4.1` 等依赖，没有新增第三方包。

## 启动

先启动票务 MCP（默认 8001）：

```powershell
python -u -X utf8 -m mcp_serve.mcp_ticket_server
```

再启动票务 A2A 服务端：

```powershell
python -u -X utf8 -m ticket_agent.a2a_server
```

| 用途 | 地址 |
| --- | --- |
| Agent Card | `http://127.0.0.1:10001/.well-known/agent-card.json` |
| A2A JSON-RPC | `http://127.0.0.1:10001/a2a/jsonrpc` |
| 健康检查 | `http://127.0.0.1:10001/health` |
| 票务 MCP（Streamable HTTP） | `http://127.0.0.1:8001/mcp` |

可覆盖的环境变量：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TICKET_MCP_URL` | `http://127.0.0.1:8001/mcp` | 票务 MCP 地址 |
| `TICKET_MCP_TIMEOUT` | `20` | MCP 连接超时秒数 |
| `TICKET_MCP_SSE_TIMEOUT` | `120` | MCP 读取超时秒数 |
| `TICKET_AGENT_HOST` | `127.0.0.1` | A2A 监听地址 |
| `TICKET_AGENT_PORT` | `10001` | A2A 监听端口 |
| `TICKET_AGENT_PUBLIC_URL` | 由 host/port 推导 | 写进 Agent Card 的外部地址 |

## A2A 客户端调用

```python
import asyncio
import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import new_text_message
from a2a.types import Role, SendMessageRequest


async def main():
    async with httpx.AsyncClient(timeout=240) as http:
        card = await A2ACardResolver(
            http, base_url="http://127.0.0.1:10001"
        ).get_agent_card()
        client = await create_client(
            agent=card,
            client_config=ClientConfig(streaming=False, httpx_client=http),
        )
        context_id = None
        for question in ("帮我查明天去成都的高铁票", "北京"):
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

同一个 `context_id` 对应同一个 LangGraph `thread_id`，所以第一轮缺少出发城市、
第二轮回复“北京”时可以继续完成查询。会话记忆保存在进程内 `InMemorySaver`，
重启服务会清空；多 worker 部署需要改为共享 checkpoint 存储。

## 验证

```powershell
python -X utf8 -m pytest tests/test_ticket_agent.py -q
```

本次验证（2026-12-29）：

- 8 个离线测试通过：日期提示词、工具发现与缓存、失败重试、A2A context 到线程映射、缺 Key 提示、Agent Card 与健康检查。
- 真实 LLM + 票务 MCP：查询“明天北京到成都的高铁票”返回 2026-12-30 的 G 字头车次和实时余票/价格；第一轮缺出发城市会反问，同上下文回复“北京”后正常查询。
- 用户仅说“帮我预订明天北京到成都的高铁票”时，Agent 只查询并询问车次/座位/乘客信息，没有擅自下单。
- 真实 A2A 端到端验证见下面的“A2A 实测”小节。

## A2A 实测

2026-12-29 使用官方 `a2a-sdk` 客户端验证服务 `127.0.0.1:10001`：

- `A2ACardResolver` 成功获取 `SmartVoyage Ticket Agent`，接口为
  `JSONRPC` / 协议 `1.0` / `http://127.0.0.1:10001/a2a/jsonrpc`，技能
  `ticket_booking`；`/health` 返回 `status=ok`。
- 第一轮问“帮我查一下明天去成都的高铁票。”，A2A task 状态为
  `TASK_STATE_COMPLETED`，回答反问出发城市。
- 使用同一 `context_id` 第二轮只回复“北京”，Agent 记住上下文并查到
  2026-12-30 北京→成都的 15 条票价/余票记录，两轮 `context_id` 相同。
