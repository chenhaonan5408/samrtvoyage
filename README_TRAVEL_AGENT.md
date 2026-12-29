# SmartVoyage 旅行 Agent（LangChain + 出行 MCP + A2A）

旅行 Agent 连接已有的**出行 MCP**，由 `config.py` 中的 LLM 根据用户意图自行选择
工具：租车、保险用 MySQL 精确查询，旅游团用 Milvus 语义检索 + RAG，预订/报名/
购买只返回模拟结果。对外同样通过标准 **A2A 1.0 JSON-RPC** 提供服务。

需要统一入口时见[总部任务分配 Agent](README_HQ_AGENT.md)（A2A `10003`）。

## 链路

```text
A2A 客户端（A2A 1.0 / JSON-RPC）
  └─ travel_agent/a2a_server.py              (127.0.0.1:10002)
       └─ travel_agent/a2a_executor.py
            └─ travel_agent/agent.py
                 ├─ LangChain create_agent + dynamic_prompt（每次调用注入当天日期）
                 ├─ LLM 自主选择六个出行工具
                 └─ travel_agent/mcp_client.py
                      └─ MultiServerMCPClient（Streamable HTTP）
                           └─ 出行 MCP：127.0.0.1:8002/mcp
                                ├─ query_car_rentals / query_insurances → MySQL 精确查询
                                ├─ query_tour_groups → Milvus 语义检索 + RAG
                                └─ book_car_rental / enroll_tour_group / purchase_insurance（模拟）
```

## 文件

| 文件 | 作用 |
| --- | --- |
| `travel_agent/prompt.py` | `build_travel_system_prompt()`：注入日期锚点，说明六工具边界、缺字段反问和模拟语义 |
| `travel_agent/mcp_client.py` | `TravelMCPClient`：发现并缓存 6 个工具，校验必需工具齐全 |
| `travel_agent/agent.py` | `create_travel_chat_model()`、`build_travel_agent()`、`TravelAgentRuntime` |
| `travel_agent/a2a_executor.py` | `TravelAgentExecutor`：执行一轮旅行对话并返回 artifact |
| `travel_agent/a2a_server.py` | FastAPI、Agent Card、A2A JSON-RPC 路由、`/health` |
| `tests/test_travel_agent.py` | 不访问 LLM / MCP 网络的 8 个单元测试 |

## 提示词模板

模板在 `travel_agent/prompt.py` 的 `TRAVEL_AGENT_PROMPT_TEMPLATE`。每次模型调用前
由 `dynamic_prompt` 注入：

```text
今天：{today}（{weekday}，时区：{timezone}）
昨天：{yesterday}
明天：{tomorrow}
后天：{day_after_tomorrow}
```

工具选择规则（由 LLM 自主判断，不做关键词路由）：

| 用户意图 | 应调用工具 | 要求 |
| --- | --- | --- |
| 租车查询 | `query_car_rentals` | 至少确认取车城市 `pickup_city` 和取车日期 `pickup_date`；缺少任一则反问，不猜 |
| 保险查询 | `query_insurances` | 按类型、保障、预算等精确查询；用户没说险种就列出候选并帮助筛选 |
| 旅游团 | `query_tour_groups` | 保留完整自然语言需求做 Milvus 语义检索；城市仅城市名精确，近似“6天左右”不传 `days` |
| 租车预订 | `book_car_rental` | 必须先用真实 `rental_id`，核对姓名、电话、天数，用户确认后调用，如实说明是模拟 |
| 报名旅游团 | `enroll_tour_group` | 使用查询得到的 `tour_id`，核对联系人、人数、班期，用户确认后调用，如实说明是模拟 |
| 购买保险 | `purchase_insurance` | 使用查询得到的 `insurance_id`，核对被保险人、份数和价格，用户确认后调用，如实说明是模拟 |

旅游团推荐中的价格、班期、余位和亮点来自 `query_tour_groups`；RAG 生成的
`answer` 只是基于召回行的推荐说明，不能覆盖数据库/服务端事实。相对日期规则同票务
Agent。租车/保险事实只来自 MySQL；三个交易工具只返回模拟结果，**不扣库存、不写
订单、不收款**。

## 安装与配置

```powershell
python -m pip install -r requirements.txt
$env:DASHSCOPE_API_KEY = [Environment]::GetEnvironmentVariable('DASHSCOPE_API_KEY','User')
```

复用天气 Agent 的 `langchain==1.7.1`、`langchain-openai==1.8.11`、
`langchain-mcp-adapters==0.3.2`、`langgraph==1.3.6`、
`a2a-sdk[http-server]==1.4.1` 等依赖，没有新增第三方包。旅行团的 Milvus 检索还
依赖运行中的 Milvus（`127.0.0.1:19530`）和已初始化的 `tour_groups` 集合。

## 启动

先启动出行 MCP（默认 8002，需要 MySQL、Milvus、DashScope Key）：

```powershell
python -u -X utf8 -m mcp_serve.mcp_travel_server
```

再启动旅行 A2A 服务端：

```powershell
python -u -X utf8 -m travel_agent.a2a_server
```

| 用途 | 地址 |
| --- | --- |
| Agent Card | `http://127.0.0.1:10002/.well-known/agent-card.json` |
| A2A JSON-RPC | `http://127.0.0.1:10002/a2a/jsonrpc` |
| 健康检查 | `http://127.0.0.1:10002/health` |
| 出行 MCP（Streamable HTTP） | `http://127.0.0.1:8002/mcp` |

可覆盖的环境变量：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TRAVEL_MCP_URL` | `http://127.0.0.1:8002/mcp` | 出行 MCP 地址 |
| `TRAVEL_MCP_TIMEOUT` | `20` | MCP 连接超时秒数 |
| `TRAVEL_MCP_SSE_TIMEOUT` | `120` | MCP 读取超时秒数 |
| `TRAVEL_AGENT_HOST` | `127.0.0.1` | A2A 监听地址 |
| `TRAVEL_AGENT_PORT` | `10002` | A2A 监听端口 |
| `TRAVEL_AGENT_PUBLIC_URL` | 由 host/port 推导 | 写进 Agent Card 的外部地址 |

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
            http, base_url="http://127.0.0.1:10002"
        ).get_agent_card()
        client = await create_client(
            agent=card,
            client_config=ClientConfig(streaming=False, httpx_client=http),
        )
        context_id = None
        for question in ("我想租辆车", "明天在成都取车，想租自动挡SUV"):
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

同一个 `context_id` 对应同一个 LangGraph `thread_id`。会话记忆存在进程内
`InMemorySaver`，重启会清空，多 worker 需要共享 checkpoint 存储。默认只监听本机，
远程访问请设置 `TRAVEL_AGENT_PUBLIC_URL` 并在网关增加认证和限流。

## 验证

```powershell
python -X utf8 -m pytest tests/test_travel_agent.py -q
```

本次验证（2026-12-29）：

- 8 个离线测试通过：日期提示词、六工具发现/缓存/失败重试、上下文线程映射、缺 Key 提示、Agent Card 与健康检查。
- 真实 LLM：缺取车城市/日期时反问；同上下文提供“明天在成都取车、自动挡 SUV”后查到 5 款车。
- 真实 LLM + Milvus + RAG：“带爸妈去云南玩 6 天、预算 3500、轻松一点”推荐 YN001（3280 元、6 天、2027 年春季班期），并提醒班期与演示数据属性。
- 真实 LLM 模拟报名 YN001（2 人）：返回 `simulated=true`、未扣名额、未生成真实订单。
- 真实 LLM 保险查询“带航班延误保障”返回 7 款产品；没有直接下单。
- 真实 A2A 端到端验证见下面的“A2A 实测”小节。

## A2A 实测

2026-12-29 使用官方 `a2a-sdk` 客户端验证服务 `127.0.0.1:10002`：

- `A2ACardResolver` 成功获取 `SmartVoyage Travel Agent`，接口为
  `JSONRPC` / 协议 `1.0` / `http://127.0.0.1:10002/a2a/jsonrpc`，技能为
  `car_rental`、`travel_insurance`、`tour_group`；`/health` 返回 `status=ok`。
- 第一轮问“我想租辆车。”，A2A task 状态为 `TASK_STATE_COMPLETED`，回答反问
  取车城市和日期；同一 `context_id` 第二轮补充“明天在成都取车，想租自动挡 SUV”
  后查到 5 款车，两轮上下文连续。
- 另一次 A2A 请求“带爸妈去云南玩 6 天、预算 3500、轻松一点”成功经过
  LLM → 出行 MCP → Milvus + RAG，返回 `YN001`、3280 元、2027 年 4–5 月班期，
  并说明演示数据和班期限制。
