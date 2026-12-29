const RAW_API_BASE = import.meta.env.VITE_API_BASE_URL || '/api'

/** 后端接口前缀；默认走 Vite 的 /api 代理，部署时可用 VITE_API_BASE_URL 覆盖。 */
export const API_BASE = RAW_API_BASE.replace(/\/+$/, '')

export class ChatApiError extends Error {
  constructor(message, { status = 0, cause } = {}) {
    super(message)
    this.name = 'ChatApiError'
    this.status = status
    this.userMessage = message
    if (cause !== undefined) this.cause = cause
  }
}

async function readErrorDetail(response) {
  try {
    const data = await response.json()
    return typeof data?.detail === 'string' ? data.detail.trim() : ''
  } catch {
    return ''
  }
}

function messageForStatus(status, detail) {
  if (status === 422) return '请求格式不正确，请刷新页面后再试。'
  if (status === 503) return detail || 'HQ Agent 正在忙或暂时不可用，请稍后重试。'
  if (status === 502) return detail || 'HQ Agent 暂时没有返回内容，请稍后重试。'
  if (status >= 500) return 'HQ Agent 处理请求时出了点问题，请稍后重试。'
  return detail || `请求失败（HTTP ${status}），请稍后重试。`
}

/** 检查 HTTP 网关是否存活；只调用 /api/health，不触发模型或数据库。 */
export async function checkHealth({ signal } = {}) {
  const response = await fetch(`${API_BASE}/health`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new ChatApiError(`健康检查失败（HTTP ${response.status}）`, { status: response.status })
  }

  let data
  try {
    data = await response.json()
  } catch (error) {
    throw new ChatApiError('HQ 服务的健康检查响应无法解析。', {
      status: response.status,
      cause: error,
    })
  }

  if (data?.status !== 'ok') {
    throw new ChatApiError('HQ 服务尚未就绪。', { status: response.status })
  }
  return data
}

/**
 * 向 HQ Agent 发送一条消息，返回它的最终文本回复。
 *
 * @param {string} text 用户消息
 * @param {{ sessionId: string, userId: string, signal?: AbortSignal }} options
 * @returns {Promise<string>}
 */
export async function askAssistant(text, { sessionId, userId, signal } = {}) {
  let response
  try {
    response = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify({
        message: text,
        session_id: sessionId,
        user_id: userId,
      }),
      signal,
    })
  } catch (error) {
    if (error?.name === 'AbortError') throw error
    throw new ChatApiError('无法连接 HQ Agent，请确认后端 HTTP 服务已启动后重试。', {
      status: 0,
      cause: error,
    })
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response)
    throw new ChatApiError(messageForStatus(response.status, detail), {
      status: response.status,
    })
  }

  let data
  try {
    data = await response.json()
  } catch (error) {
    throw new ChatApiError('HQ 服务返回了无法识别的内容，请稍后重试。', {
      status: response.status,
      cause: error,
    })
  }

  const reply = typeof data?.reply === 'string' ? data.reply.trim() : ''
  if (!reply) {
    throw new ChatApiError('HQ Agent 暂时没有返回内容，请稍后重试。', {
      status: response.status,
    })
  }
  return reply
}
