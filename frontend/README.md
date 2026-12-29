# SmartVoyage 旅行助手 · 前端

SmartVoyage 的旅行助手对话页，使用 **Vue 3 + Vite** 实现。聊天请求现在通过后端 HQ HTTP 网关发送给真实的 SmartVoyage HQ Agent；前端不再内置演示回复。

## 页面能力

- 单页对话式布局：欢迎区、快捷问题卡片、会话历史、消息区与输入区。
- 通过 `POST /api/chat` 调用 HQ Agent；加载页面和窗口重新聚焦时调用 `GET /api/health` 检查服务状态。
- 回复等待期间显示“正在整理思路”；请求失败时显示离线状态和可读的错误提示，接口恢复后可重新发送。
- 会话历史与当前选中的会话保存在浏览器 `localStorage`，刷新页面后可继续查看。
- 支持开启新对话、删除会话（需确认）、复制助手回复。删除会话目前只清除浏览器本地记录，不会删除服务端 HQ 记忆。
- 回车发送、`Shift + Enter` 换行；处理中文输入法组合输入，避免选词时误发送。
- 窄屏下侧栏变为抽屉，可使用遮罩、关闭按钮或 `Esc` 收起；桌面端可折叠侧栏。
- HQ 回复目前按纯文本显示并保留换行，不解析 Markdown。

## 本地运行

需要 Node.js `^20.19.0 || >=22.12.0`（已在 Node.js 24 上验证），并先启动 HQ HTTP 网关、三个子 Agent 及其依赖服务。

在项目根目录打开一个 PowerShell：

```powershell
Copy-Item .env.example .env
# 编辑 .env，填入 DashScope、MySQL、和风天气等本地敏感配置
python -m pip install -r requirements.txt
python -u -X utf8 -m hq_agent.http_server
```

`.env` 模板见项目根目录的 `.env.example`，真实的 `.env` 已被 `.gitignore` 忽略，不要提交。

网关默认监听 `http://127.0.0.1:10004`；浏览器可先访问 `http://127.0.0.1:10004/api/health` 确认返回 `{"status":"ok", ...}`。

再打开另一个终端启动前端：

```bash
cd frontend
npm install
npm run dev
```

打开 `http://localhost:5173`。如果终端提示找不到 `vite`，通常是还没有执行 `npm install`。Vite 会把前端的 `/api` 请求代理到 `http://127.0.0.1:10004`。

生产构建与本地预览：

```bash
npm run build
npm run preview
```

`npm run preview` 默认在 `http://localhost:4173` 提供 `dist/`，同样代理 `/api` 到 `http://127.0.0.1:10004`。

## 前后端约定

| 项目 | 约定 |
| --- | --- |
| 前端 API 前缀 | 默认 `/api`，由 Vite 代理到 HQ HTTP 网关 |
| 开发代理目标 | `VITE_DEV_PROXY_TARGET`，默认 `http://127.0.0.1:10004` |
| 部署时接口前缀 | 构建前设置 `VITE_API_BASE_URL`；默认使用同源 `/api` |
| 健康检查 | `GET /api/health` |
| 对话接口 | `POST /api/chat`，请求体 `{ "message": "...", "session_id": "...", "user_id": "..." }`，返回 `{ "reply": "...", "session_id": "...", "user_id": "..." }` |
| 错误响应 | 非 2xx 时后端返回 `{ "detail": "..." }`；前端会把常见错误转成可读中文提示 |

- 一个前端对话对应一个稳定的 `session_id`；新建对话会生成新的 `session_id`。同一对话的追问会复用这个 ID，以续接 HQ 的短期记忆。
- 浏览器首次打开时生成一个 `user_id` 并长期保存，用于跨会话的用户偏好；它保存在 `smartvoyage:chat:user:v1`。
- 聊天数据保存在 `smartvoyage:chat:v2`（包含会话数组和当前选中会话），旧的静态版 `v1` 数据不会读取。清除站点数据会重新生成 `user_id` 并清空本地会话。
- 如果前后端部署在不同源，需要配置 `HQ_HTTP_CORS_ORIGINS`（逗号分隔的来源列表，默认允许本机 `5173`、`4173`），或通过同源反向代理转发 `/api`。
- 该接口是同步 JSON 响应，不是流式输出；默认未开启鉴权，网关应只监听本机或置于带认证/限流的反向代理之后。

## 目录结构

```text
frontend/
├─ public/
│  └─ favicon.svg
├─ src/
│  ├─ App.vue                  # 聊天页界面、交互与组件内样式
│  ├─ main.js                  # 应用入口与字体加载
│  ├─ chat/
│  │  └─ api.js                # /api/health、/api/chat 请求与错误转换
│  ├─ components/
│  │  └─ BrandMark.vue         # 品牌标志
│  └─ styles/
│     └─ main.css              # 全局设计变量、重置样式与基础样式
├─ index.html
├─ package.json
├─ vite.config.js
└─ README.md
```

## 验证

2026-12-29 接入后已完成的检查：

- `npm run build` 通过（Vite 8.4.6，2243 个模块）。
- 使用 Microsoft Edge 无头浏览器对运行中的页面和 HQ HTTP 网关完成桌面端（1440 × 1000）与移动端（390 × 844）实机检查，40 项检查全部通过。
- 覆盖：真实天气问答与同会话追问、“你好”通用问答、新对话生成新 `session_id`、同一用户 ID、刷新后历史恢复、接口中断时的错误提示与离线状态、恢复后聚焦重连并重试成功、移动端侧栏与无横向溢出、控制台无未预期错误。
- 四条快捷问题均通过同一个 HTTP 网关实测返回 200；其中“带爸妈去云南玩 6 天”返回了匹配的云南旅游团演示行程。
- 后端全量测试为 **116 passed**（含 18 个新增 HTTP 接口测试）。

接口的完整说明见项目根目录的 [README_HQ_AGENT.md](../README_HQ_AGENT.md)。
