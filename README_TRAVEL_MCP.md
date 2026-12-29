# SmartVoyage 出行 MCP 服务

> 需要自然语言对话与 A2A 协议入口？见[旅行 Agent（LangChain + A2A）](README_TRAVEL_AGENT.md)。
> 火车/高铁/航班/演唱会票务见[票务 Agent](README_TICKET_AGENT.md)。

本项目新增了旅行出行 MCP 服务，一个服务提供 6 个工具：

| 工具 | 数据来源 | 是否写业务数据 | 说明 |
| --- | --- | --- | --- |
| `query_car_rentals` | MySQL `car_rentals` | 否 | 按取还城市、日期、车型、挡位、座位、价格等精确查询 |
| `query_insurances` | MySQL `insurances` | 否 | 按类型、公司、保障关键词、保额、价格等精确查询 |
| `query_tour_groups` | Milvus `tour_groups` + DashScope | 否 | 1024 维语义召回，可选城市/天数/预算/名额过滤，再由 LLM 基于召回结果生成推荐说明（RAG） |
| `book_car_rental` | MySQL 读校验 | **否，模拟** | 校验车辆存在且 `total_available > 0`，计算估算租金并生成模拟订单号 |
| `enroll_tour_group` | Milvus 读校验 | **否，模拟** | 校验旅游团存在且剩余名额足够，计算团费并生成模拟团号 |
| `purchase_insurance` | MySQL 读校验 | **否，模拟** | 校验保险存在，计算估算总价并生成模拟保单号 |

> 三个预定/报名/购买工具只做业务规则校验并返回 `simulated: true`，**不会写数据库、不会扣库存、不会扣名额、不会收款**。所有查询工具只执行只读查询。

## 链路

```text
MCP 客户端（Streamable HTTP）
  └─ mcp_serve/mcp_travel_server.py  (0.0.0.0:8002, /mcp)
       ├─ query_car_rentals / query_insurances / 模拟交易
       │    └─ utils/travel_tool.py -> utils/db_pool.py -> MySQL
       └─ query_tour_groups
            └─ utils/tour_group_rag.py
                 ├─ DashScope text-embedding-v3 -> 1024 维查询向量
                 ├─ Milvus tour_groups IVF_FLAT / COSINE 语义检索
                 └─ DashScope 大模型仅依据召回旅游团生成推荐（失败自动回退为结构化摘要）
```

## 初始化

### 1. 启动 Milvus 和 Attu

```powershell
docker compose -f docker/milvus/docker-compose.yml up -d
docker compose -f docker/milvus/docker-compose.yml ps
```

- Milvus：`http://127.0.0.1:19530`
- Attu 可视化：`http://127.0.0.1:8080`（首次已在本机创建 `admin`，密码文件见 `docker/milvus/README.md`）

### 2. 安装依赖

```powershell
python -m pip install -r requirements.txt
```

Milvus 服务端为 2.6.28，因此 SDK 固定为 `pymilvus==2.6.19`；不要直接使用 3.x SDK 连接该服务。

### 3. 配置 API Key

旅游团查询需要 Embedding 和 RAG 生成，MCP 服务进程必须能读取 `DASHSCOPE_API_KEY`。

```powershell
# 当前终端临时设置（把 sk-... 换成自己的 Key）
$env:DASHSCOPE_API_KEY = "sk-..."
```

`config.py` 中的 Embedding URL、模型名、集合名和维度会被复用。也可以在启动进程前用
`MILVUS_URI` 覆盖 Milvus 地址（容器内访问时可设为 `http://standalone:19530`）。

### 4. 初始化旅游团索引

```powershell
python -X utf8 sql/init_tour_group_rag.py
```

- 脚本把内置的 21 条演示旅游团数据生成向量，写入 Milvus 的 `tour_groups` 集合（IVF_FLAT，COSINE，1024 维）。
- 初始化脚本会删除并重建 `tour_groups` 集合，**只影响 Milvus 演示索引，不修改 MySQL 或其他集合**。
- 演示班期的原始日期已在过去；脚本会在写入时把已过期日期自动向后滚动年份，避免 RAG 推荐过期团。MySQL 真实业务日期不会被改动。
- 21 条约 20 多秒（取决于 Embedding API 网络）。

## 启动 MCP

```powershell
python -u -X utf8 mcp_serve/mcp_travel_server.py
```

默认监听 `0.0.0.0:8002`，Streamable HTTP MCP 端点为：

```text
http://127.0.0.1:8002/mcp
```

可用环境变量覆盖：

| 环境变量 | 默认值 |
| --- | --- |
| `TRAVEL_MCP_HOST` / `MCP_HOST` | `0.0.0.0` |
| `TRAVEL_MCP_PORT` / `MCP_PORT` | `8002` |
| `TRAVEL_MCP_PATH` / `MCP_PATH` | `/mcp` |

天气 MCP 默认 8000，票务 MCP 默认 8001，出行 MCP 默认 8002。与其他 MCP 一样通过 Streamable HTTP 接入；在 MCP 客户端里把服务器地址配置为上面的 `/mcp` 地址即可。

## 工具调用示例

### MySQL 精确查询（租车）

```json
{
  "pickup_city": "成都",
  "pickup_date": "2026-12-30",
  "car_type": "SUV",
  "transmission": "自动挡",
  "min_seats": 5,
  "max_price_per_day": 300,
  "only_available": true
}
```

`query_car_rentals` 返回的 `car_rentals[].id` 传入 `book_car_rental` 的 `rental_id`。
`car_type` 支持 `经济型 / SUV / 豪华型 / MPV`，`transmission` 支持 `自动挡 / 手动挡`。
城市、日期、车型、挡位为精确匹配，`company`、`car_model` 支持关键词模糊匹配；不传的条件表示不限。

### MySQL 精确查询（保险）

```json
{
  "insurance_type": "意外型",
  "coverage_keyword": "医疗",
  "max_price": 50,
  "requires_flight_delay": false
}
```

`query_insurances` 返回的 `insurances[].id` 传入 `purchase_insurance` 的 `insurance_id`。
`insurance_type` 支持 `综合型 / 意外型 / 医疗型 / 境外型`。

### Milvus 语义检索 + RAG（旅游团）

```json
{
  "query": "下个月带父母去云南，想看雪山和古城，行程轻松一点，6天左右预算3500",
  "city": "丽江",
  "days": 6,
  "max_price": 3500,
  "min_seats": 2,
  "limit": 5
}
```

- `query` 必须保留用户的自然语言偏好；结构化字段用于硬过滤，不确定时留空/传 0。
- 返回 `tours`（`tour_id`、名称、价格、名额、日期、亮点、相似度 `score`）和 `answer`（RAG 推荐说明）。
- `answer_source` 为 `llm` 表示模型生成成功；为 `fallback` 或 `no_results` 时仍有可用结构化结果/无结果提示。
- `enroll_tour_group` 的 `tour_id` 必须来自 `tours[].tour_id`，例如 `YN001`。

### 模拟交易

```json
{"rental_id": 14, "renter_name": "张三", "rental_days": 3}
{"tour_id": "YN001", "contact_name": "张三", "participants": 2}
{"insurance_id": 6, "insured_name": "张三", "quantity": 1}
```

分别调用 `book_car_rental`、`enroll_tour_group`、`purchase_insurance`。成功结果包含 `simulated: true`、`order_no`/`policy_no` 以及估算金额，可据此向用户说明这是**模拟结果**。

## 文件

| 文件 | 作用 |
| --- | --- |
| `mcp_serve/mcp_travel_server.py` | 出行 MCP Server，6 个 `@mcp.tool()` 协议封装 |
| `utils/travel_tool.py` | MySQL 查询、参数校验、3 个模拟交易 |
| `utils/tour_group_rag.py` | Embedding、Milvus 检索、按团号查详情、RAG 生成及回退 |
| `sql/init_tour_group_rag.py` | 初始化 21 条旅游团演示向量 |
| `tests/test_travel_tool.py`、`tests/test_tour_group_rag.py` | 不依赖真实外部服务的单元测试 |

## 测试

```powershell
python -X utf8 -m pytest -q
```

已实际验证：

- MySQL 租车/保险查询返回真实库中数据；
- `query_tour_groups` 经过 Embedding → Milvus → RAG 返回 `YN001` 并带结构化推荐；
- MCP 协议层已列出并调用全部 6 个工具，三个模拟交易均返回 `simulated: true`。

## 相关文档

- [天气查询 Agent（LangChain + 天气 MCP 客户端 + A2A 服务端）](README_WEATHER_AGENT.md)
- [总部任务分配 Agent（启发式路由 + 规划/ReAct + MySQL 持久化记忆）](README_HQ_AGENT.md)
