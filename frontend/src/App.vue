<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  ArrowUp,
  ArrowUpRight,
  CalendarDays,
  Check,
  CloudSun,
  Copy,
  Info,
  MessageCircle,
  PanelLeft,
  Plus,
  Sparkles,
  Ticket,
  TrainFront,
  Trash2,
  X,
} from '@lucide/vue'
import BrandMark from './components/BrandMark.vue'
import { askAssistant, checkHealth } from './chat/api'

const STORAGE_KEY = 'smartvoyage:chat:v2'
const USER_KEY = 'smartvoyage:chat:user:v1'
const DAY = 24 * 60 * 60 * 1000

const quickPrompts = [
  {
    label: '跟团慢游',
    title: '带爸妈去云南玩 6 天',
    description: '预算 3500 元，想找节奏轻松的行程。',
    prompt: '带爸妈去云南玩 6 天，预算 3500、轻松一点',
    icon: CalendarDays,
    tone: 'clay',
  },
  {
    label: '交通票务',
    title: '北京 → 成都怎么走',
    description: '高铁车次、时间与选择建议。',
    prompt: '12 月 30 日从北京到成都，高铁有哪些车次？',
    icon: TrainFront,
    tone: 'forest',
  },
  {
    label: '天气查询',
    title: '十二月去成都穿什么',
    description: '湿冷天气的穿衣与随身清单。',
    prompt: '12 月底去成都，天气怎么样？要带什么衣服？',
    icon: CloudSun,
    tone: 'sun',
  },
  {
    label: '演出活动',
    title: '成都有哪些演唱会',
    description: '三场演出的时间、场馆与票价。',
    prompt: '最近成都有哪些演唱会可以看？',
    icon: Ticket,
    tone: 'sky',
  },
]

function makeId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID()
  return `chat-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

function formatClock(date = new Date()) {
  return new Intl.DateTimeFormat('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).format(date)
}

function loadOrCreateUserId() {
  try {
    const saved = window.localStorage.getItem(USER_KEY)
    if (saved && saved.trim() && saved.length <= 128) return saved.trim()

    const fresh = `web-${makeId()}`
    window.localStorage.setItem(USER_KEY, fresh)
    return fresh
  } catch {
    return `web-${makeId()}`
  }
}

const clientUserId = loadOrCreateUserId()

function loadState() {
  const fallback = () => ({ conversations: [], activeId: null })

  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (raw === null) return fallback()

    const data = JSON.parse(raw)
    if (!data || !Array.isArray(data.conversations)) return fallback()

    const conversations = data.conversations
      .filter(
        (item) =>
          item &&
          typeof item.id === 'string' &&
          item.id.trim().length > 0 &&
          item.id.length <= 128 &&
          Array.isArray(item.messages),
      )
      .map((item) => ({
        id: item.id,
        title: typeof item.title === 'string' && item.title.trim() ? item.title : '新对话',
        createdAt: Number.isFinite(item.createdAt) ? item.createdAt : Date.now(),
        updatedAt: Number.isFinite(item.updatedAt) ? item.updatedAt : Date.now(),
        messages: item.messages
          .filter(
            (message) =>
              message &&
              (message.role === 'user' || message.role === 'assistant') &&
              typeof message.text === 'string',
          )
          .map((message) => ({
            id: typeof message.id === 'string' ? message.id : makeId(),
            role: message.role,
            text: message.text,
            time: typeof message.time === 'string' ? message.time : '',
            error: message.error === true,
          })),
      }))

    const activeId = conversations.some((item) => item.id === data.activeId) ? data.activeId : null
    return { conversations, activeId }
  } catch {
    return fallback()
  }
}

const mobileQuery = window.matchMedia('(max-width: 920px)')
const isMobile = ref(mobileQuery.matches)
const sidebarOpen = ref(!mobileQuery.matches)

const initialState = loadState()
const conversations = ref(initialState.conversations)
const activeId = ref(initialState.activeId)
const input = ref('')
const pendingIds = ref([])
const copiedId = ref(null)
const agentStatus = ref('checking')
const scrollEl = ref(null)
const textareaEl = ref(null)
let copyResetTimer = null
let healthController = null
const controllers = new Map()

const activeConversation = computed(
  () => conversations.value.find((conversation) => conversation.id === activeId.value) ?? null,
)
const sortedConversations = computed(() =>
  [...conversations.value].sort((a, b) => b.updatedAt - a.updatedAt),
)
const activeIsPending = computed(
  () => activeId.value !== null && pendingIds.value.includes(activeId.value),
)
const canSend = computed(() => input.value.trim().length > 0 && !activeIsPending.value)
const agentStatusLabel = computed(
  () =>
    ({
      checking: 'SmartVoyage HQ · 正在检查服务',
      online: 'SmartVoyage HQ · 已连接',
      offline: 'SmartVoyage HQ · 服务离线',
    })[agentStatus.value],
)
const agentNoteTitle = computed(
  () =>
    ({
      checking: '正在连接 HQ Agent',
      online: 'HQ Agent 已连接',
      offline: 'HQ 服务未连接',
    })[agentStatus.value],
)
const agentNoteText = computed(
  () =>
    ({
      checking: '正在确认后端 HTTP 接口的状态…',
      online: '由 HQ Agent 实时调度，重要信息请以实际为准。',
      offline: '请确认 10004 端口的 HQ HTTP 服务已启动。',
    })[agentStatus.value],
)

function persistState() {
  try {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ conversations: conversations.value, activeId: activeId.value }),
    )
  } catch {
    // localStorage 不可用时，页面仍可在内存中正常对话。
  }
}

function prefersReducedMotion() {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
}

async function refreshAgentHealth() {
  healthController?.abort()
  const controller = new AbortController()
  healthController = controller

  try {
    await checkHealth({ signal: controller.signal })
    if (healthController === controller) agentStatus.value = 'online'
  } catch (error) {
    if (error?.name !== 'AbortError' && healthController === controller) {
      agentStatus.value = 'offline'
    }
  }
}

function scrollToBottom(behavior = 'smooth') {
  const el = scrollEl.value
  if (!el) return
  el.scrollTo({
    top: el.scrollHeight,
    behavior: prefersReducedMotion() ? 'auto' : behavior,
  })
}

function scrollToTop() {
  if (scrollEl.value) scrollEl.value.scrollTop = 0
}

function titleFromText(text) {
  const clean = text.replace(/\s+/g, ' ').replace(/[？?。！!，,、：:；;]+$/u, '').trim()
  const chars = Array.from(clean)
  return chars.length > 16 ? `${chars.slice(0, 16).join('')}…` : chars.join('')
}

function lastPreview(conversation) {
  const message = conversation.messages[conversation.messages.length - 1]
  if (!message) return '还没有消息'
  const chars = Array.from(message.text.replace(/\s+/g, ' ').trim())
  return chars.length > 38 ? `${chars.slice(0, 38).join('')}…` : chars.join('')
}

function formatThreadTime(timestamp) {
  const date = new Date(timestamp)
  const now = new Date()
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const startOfDate = new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime()
  const dayDiff = Math.round((startOfToday - startOfDate) / DAY)

  if (dayDiff === 0) return `今天 ${formatClock(date)}`
  if (dayDiff === 1) return '昨天'
  if (date.getFullYear() === now.getFullYear()) {
    return `${date.getMonth() + 1}月${date.getDate()}日`
  }
  return `${date.getFullYear()}年${date.getMonth() + 1}月${date.getDate()}日`
}

function selectConversation(id) {
  activeId.value = id
  input.value = ''
  copiedId.value = null
  if (isMobile.value) sidebarOpen.value = false
  nextTick(() => scrollToBottom('auto'))
}

function startNewChat() {
  activeId.value = null
  input.value = ''
  copiedId.value = null
  if (isMobile.value) sidebarOpen.value = false
  nextTick(() => {
    scrollToTop()
    textareaEl.value?.focus({ preventScroll: true })
  })
}

async function respondIn(conversationId) {
  const source = conversations.value.find((conversation) => conversation.id === conversationId)
  const lastUserMessage = [...(source?.messages ?? [])].reverse().find((message) => message.role === 'user')

  const controller = new AbortController()
  controllers.set(conversationId, controller)

  let reply = ''
  let failed = false
  try {
    reply = await askAssistant(lastUserMessage?.text ?? '', {
      sessionId: conversationId,
      userId: clientUserId,
      signal: controller.signal,
    })
    agentStatus.value = 'online'
  } catch (error) {
    if (error?.name === 'AbortError') return

    failed = true
    reply = error?.userMessage || 'HQ Agent 暂时没有响应，请稍后再试。'
    if (error?.status === 0) agentStatus.value = 'offline'
    else if (error?.status && error.status < 500) agentStatus.value = 'online'
  } finally {
    if (controllers.get(conversationId) === controller) controllers.delete(conversationId)
    pendingIds.value = pendingIds.value.filter((id) => id !== conversationId)
  }

  const target = conversations.value.find((conversation) => conversation.id === conversationId)
  if (!target) return

  target.messages.push({
    id: makeId(),
    role: 'assistant',
    text: reply,
    time: formatClock(new Date()),
    error: failed,
  })
  target.updatedAt = Date.now()

  if (activeId.value === conversationId) {
    nextTick(() => scrollToBottom())
  }
}

function sendMessage(overrideText) {
  const raw = typeof overrideText === 'string' ? overrideText : input.value
  const text = raw.trim()
  if (!text) return

  let conversation = activeConversation.value
  if (conversation && pendingIds.value.includes(conversation.id)) return

  if (!conversation) {
    const id = makeId()
    conversations.value.unshift({
      id,
      title: titleFromText(text),
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: [],
    })
    activeId.value = id
    conversation = conversations.value.find((item) => item.id === id)
  }

  if (!conversation) return

  const isFirstUserMessage = !conversation.messages.some((message) => message.role === 'user')
  conversation.messages.push({
    id: makeId(),
    role: 'user',
    text,
    time: formatClock(new Date()),
  })
  if (isFirstUserMessage) conversation.title = titleFromText(text)
  conversation.updatedAt = Date.now()

  if (typeof overrideText !== 'string') input.value = ''
  pendingIds.value = [...pendingIds.value, conversation.id]

  nextTick(() => {
    scrollToBottom()
    textareaEl.value?.focus({ preventScroll: true })
  })

  respondIn(conversation.id)
}

function handleEnter(event) {
  if (event.shiftKey) return
  if (event.isComposing || event.keyCode === 229) return
  event.preventDefault()
  sendMessage()
}

function deleteConversation(conversation) {
  const confirmed = window.confirm(`删除「${conversation.title}」这段对话？`)
  if (!confirmed) return

  controllers.get(conversation.id)?.abort()
  conversations.value = conversations.value.filter((item) => item.id !== conversation.id)
  pendingIds.value = pendingIds.value.filter((id) => id !== conversation.id)
  if (activeId.value === conversation.id) {
    activeId.value = null
    input.value = ''
    nextTick(() => scrollToTop())
  }
}

async function copyMessage(message) {
  try {
    if (!navigator.clipboard) return
    await navigator.clipboard.writeText(message.text)
    copiedId.value = message.id
    if (copyResetTimer) clearTimeout(copyResetTimer)
    copyResetTimer = setTimeout(() => {
      copiedId.value = null
    }, 1600)
  } catch {
    // 剪贴板权限不可用时，不打断对话。
  }
}

function resizeComposer() {
  const el = textareaEl.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = `${Math.min(el.scrollHeight, 152)}px`
}

function handleBreakpointChange(event) {
  isMobile.value = event.matches
  sidebarOpen.value = !event.matches
}

function handleGlobalKeydown(event) {
  if (event.key === 'Escape' && isMobile.value && sidebarOpen.value) {
    sidebarOpen.value = false
  }
}

watch([conversations, activeId], persistState, { deep: true })
watch(input, () => nextTick(resizeComposer))

onMounted(() => {
  mobileQuery.addEventListener('change', handleBreakpointChange)
  window.addEventListener('keydown', handleGlobalKeydown)
  window.addEventListener('focus', refreshAgentHealth)
  persistState()
  nextTick(resizeComposer)
  refreshAgentHealth()
})

onBeforeUnmount(() => {
  mobileQuery.removeEventListener('change', handleBreakpointChange)
  window.removeEventListener('keydown', handleGlobalKeydown)
  window.removeEventListener('focus', refreshAgentHealth)
  healthController?.abort()
  for (const controller of controllers.values()) controller.abort()
  if (copyResetTimer) clearTimeout(copyResetTimer)
})
</script>

<template>
  <div class="app-frame" :class="{ 'is-sidebar-closed': !sidebarOpen }">
    <div
      v-if="isMobile && sidebarOpen"
      class="sidebar-backdrop"
      aria-hidden="true"
      @click="sidebarOpen = false"
    ></div>

    <aside
      id="chat-sidebar"
      class="sidebar"
      :class="{ 'is-open': sidebarOpen }"
      :inert="isMobile && !sidebarOpen"
      aria-label="对话侧栏"
    >
      <div class="sidebar-head">
        <div class="brand">
          <BrandMark />
          <div class="brand-copy">
            <span class="brand-name">Smart<em>Voyage</em></span>
            <span class="brand-tag">你的智能旅行搭档</span>
          </div>
        </div>
        <button
          type="button"
          class="icon-btn sidebar-close-btn"
          aria-label="关闭侧边栏"
          @click="sidebarOpen = false"
        >
          <X :size="19" aria-hidden="true" />
        </button>
      </div>

      <button type="button" class="new-chat-btn" @click="startNewChat">
        <span class="new-chat-btn__icon"><Plus :size="18" aria-hidden="true" /></span>
        <span>开启新对话</span>
        <Sparkles class="new-chat-btn__spark" :size="16" aria-hidden="true" />
      </button>

      <div class="history-head">
        <span>最近对话</span>
        <span class="history-count">{{ conversations.length }}</span>
      </div>

      <div class="history-list">
        <div v-if="!sortedConversations.length" class="history-empty">
          <MessageCircle :size="22" aria-hidden="true" />
          <p>还没有对话</p>
          <span>问点什么，开启第一段旅程。</span>
        </div>

        <div
          v-for="conversation in sortedConversations"
          :key="conversation.id"
          class="thread-item"
          :class="{ 'is-active': conversation.id === activeId }"
        >
          <button
            type="button"
            class="thread-select"
            :aria-current="conversation.id === activeId ? 'true' : undefined"
            @click="selectConversation(conversation.id)"
          >
            <span class="thread-title-row">
              <span class="thread-title">{{ conversation.title }}</span>
            </span>
            <span class="thread-preview">{{ lastPreview(conversation) }}</span>
            <span class="thread-meta">
              {{ formatThreadTime(conversation.updatedAt) }}
              <span v-if="pendingIds.includes(conversation.id)" class="thread-pending">
                · 回复中
              </span>
            </span>
          </button>
          <button
            type="button"
            class="thread-delete"
            :aria-label="`删除对话：${conversation.title}`"
            title="删除对话"
            @click="deleteConversation(conversation)"
          >
            <Trash2 :size="15" aria-hidden="true" />
          </button>
        </div>
      </div>

      <div class="sidebar-foot">
        <div class="demo-note">
          <span class="demo-note__icon"><Info :size="16" aria-hidden="true" /></span>
          <div>
            <strong>{{ agentNoteTitle }}</strong>
            <p>{{ agentNoteText }}</p>
          </div>
        </div>
      </div>
    </aside>

    <main class="chat-panel" :inert="isMobile && sidebarOpen">
      <header class="chat-header">
        <div class="chat-header__left">
          <button
            type="button"
            class="icon-btn"
            :aria-expanded="sidebarOpen"
            aria-controls="chat-sidebar"
            :aria-label="sidebarOpen ? '收起侧边栏' : '展开侧边栏'"
            @click="sidebarOpen = !sidebarOpen"
          >
            <PanelLeft :size="19" aria-hidden="true" />
          </button>
          <div class="assistant-id">
            <BrandMark class="assistant-id__mark" />
            <div class="assistant-id__copy">
              <span class="assistant-id__name">
                旅行助手
                <span
                  class="status-dot"
                  :class="`status-dot--${agentStatus}`"
                  :data-status="agentStatus"
                  aria-hidden="true"
                ></span>
              </span>
              <span class="assistant-id__meta" role="status" aria-live="polite">
                {{ agentStatusLabel }}
              </span>
            </div>
          </div>
        </div>

        <div class="chat-header__right">
          <span class="header-quote">把琐碎交给我，把风景留给你。</span>
          <button type="button" class="new-chat-mini" @click="startNewChat">
            <Plus :size="16" aria-hidden="true" />
            新对话
          </button>
        </div>
      </header>

      <div ref="scrollEl" class="chat-scroll">
        <section v-if="!activeConversation" class="welcome" aria-labelledby="welcome-title">
          <div class="welcome-doodle" aria-hidden="true">
            <svg viewBox="0 0 240 150" fill="none">
              <path
                d="M10 126C48 36 142 28 214 78"
                stroke="currentColor"
                stroke-width="1.5"
                stroke-linecap="round"
                stroke-dasharray="3 8"
              />
              <circle cx="10" cy="126" r="6" fill="var(--clay)" />
              <path d="M212 64l23 14-27 7 5-10-1-11Z" fill="currentColor" />
              <circle cx="180" cy="25" r="23" stroke="currentColor" stroke-width="1.2" />
              <circle
                cx="180"
                cy="25"
                r="14"
                stroke="currentColor"
                stroke-width="1.2"
                stroke-dasharray="2 5"
              />
            </svg>
          </div>

          <div class="welcome-copy">
            <span class="eyebrow">
              <span class="eyebrow__line" aria-hidden="true"></span>
              SmartVoyage travel companion
            </span>
            <h1 id="welcome-title">下一程，<br /><em>想去哪里？</em></h1>
            <p class="welcome-lead">
              天气、车票、演出或是一整段行程——把想法说给我听，让出发变简单。
            </p>
          </div>

          <div class="prompt-section">
            <div class="prompt-section__head">
              <span>从一个问题开始</span>
              <span class="prompt-section__hint">点击即可发送</span>
            </div>
            <div class="prompt-grid">
              <button
                v-for="item in quickPrompts"
                :key="item.label"
                type="button"
                class="prompt-card"
                :class="`prompt-card--${item.tone}`"
                @click="sendMessage(item.prompt)"
              >
                <span class="prompt-card__top">
                  <span class="prompt-card__icon">
                    <component :is="item.icon" :size="20" aria-hidden="true" />
                  </span>
                  <span class="prompt-card__label">{{ item.label }}</span>
                  <ArrowUpRight class="prompt-card__arrow" :size="18" aria-hidden="true" />
                </span>
                <span class="prompt-card__title">{{ item.title }}</span>
                <span class="prompt-card__desc">{{ item.description }}</span>
              </button>
            </div>
          </div>

          <p class="welcome-note">
            <Info :size="14" aria-hidden="true" />
            回答由 SmartVoyage HQ Agent 调度生成，票务与天气为演示数据，请以实际信息为准。
          </p>
        </section>

        <template v-else>
          <h1 class="sr-only">SmartVoyage 旅行助手对话</h1>
          <div class="message-list" role="log" aria-label="对话消息" aria-live="polite">
            <article
              v-for="message in activeConversation.messages"
              :key="message.id"
              class="message"
              :class="[`message--${message.role}`, { 'message--error': message.error }]"
            >
              <div v-if="message.role === 'assistant'" class="message__avatar">
                <BrandMark />
              </div>
              <div class="message__body">
                <div v-if="message.role === 'assistant'" class="message__byline">
                  <span>SmartVoyage 助手</span>
                  <span class="message__tag">{{ message.error ? '连接提示' : 'HQ Agent' }}</span>
                </div>
                <div class="message__bubble">
                  <p>{{ message.text }}</p>
                </div>
                <div class="message__meta">
                  <span>{{ message.time }}</span>
                  <button
                    v-if="message.role === 'assistant' && !message.error"
                    type="button"
                    class="copy-btn"
                    :aria-label="copiedId === message.id ? '已复制回复' : '复制回复'"
                    @click="copyMessage(message)"
                  >
                    <Check v-if="copiedId === message.id" :size="14" aria-hidden="true" />
                    <Copy v-else :size="14" aria-hidden="true" />
                    <span>{{ copiedId === message.id ? '已复制' : '复制' }}</span>
                  </button>
                </div>
              </div>
            </article>

            <article
              v-if="pendingIds.includes(activeConversation.id)"
              class="message message--assistant message--typing"
              aria-label="HQ Agent 正在回复"
            >
              <div class="message__avatar">
                <BrandMark />
              </div>
              <div class="message__body">
                <div class="message__byline">
                  <span>SmartVoyage 助手</span>
                  <span class="message__tag">HQ Agent 正在处理</span>
                </div>
                <div class="typing-bubble" aria-hidden="true">
                  <span></span><span></span><span></span>
                </div>
              </div>
            </article>
          </div>
        </template>
      </div>

      <footer class="composer-area">
        <form class="composer" @submit.prevent="sendMessage()">
          <label for="chat-input" class="sr-only">输入旅行问题</label>
          <textarea
            id="chat-input"
            ref="textareaEl"
            v-model="input"
            class="composer__input"
            rows="1"
            maxlength="1000"
            placeholder="问问天气、车票、演出，或让我帮你安排一段行程…"
            @keydown.enter="handleEnter"
            @input="resizeComposer"
          ></textarea>
          <button
            type="submit"
            class="send-btn"
            :disabled="!canSend"
            :aria-label="activeIsPending ? '助手正在回复' : '发送消息'"
          >
            <ArrowUp :size="20" aria-hidden="true" />
          </button>
        </form>
        <div class="composer-foot">
          <span><kbd>Enter</kbd> 发送 · <kbd>Shift</kbd> + <kbd>Enter</kbd> 换行</span>
          <span class="composer-foot__note">
            {{ agentStatus === 'online' ? 'HQ Agent 已连接' : agentStatus === 'offline' ? 'HQ 服务离线' : '正在检查 HQ 服务' }}
          </span>
        </div>
      </footer>
    </main>
  </div>
</template>

<style scoped>
.app-frame {
  display: flex;
  width: 100%;
  max-width: 1560px;
  height: 100dvh;
  margin: 0 auto;
  padding: 18px;
  gap: 16px;
}

.sidebar {
  display: flex;
  flex: 0 0 296px;
  flex-direction: column;
  width: 296px;
  padding: 24px 18px 18px;
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.76);
  border-radius: 28px;
  background: linear-gradient(180deg, rgba(255, 253, 247, 0.94), rgba(250, 246, 237, 0.86));
  box-shadow: var(--shadow-panel);
  backdrop-filter: blur(16px);
}

.app-frame.is-sidebar-closed .sidebar {
  display: none;
}

.sidebar-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 2px 6px 0;
}

.brand {
  display: flex;
  align-items: center;
  gap: 11px;
  min-width: 0;
}

.brand :deep(.brand-mark) {
  width: 40px;
  height: 40px;
}

.brand-copy {
  display: flex;
  flex-direction: column;
  line-height: 1.2;
  min-width: 0;
}

.brand-name {
  font-size: 1.08rem;
  font-weight: 800;
  letter-spacing: -0.035em;
  color: var(--ink);
  white-space: nowrap;
}

.brand-name em {
  font-style: normal;
  color: var(--clay);
}

.brand-tag {
  margin-top: 4px;
  color: var(--muted);
  font-size: 0.66rem;
  letter-spacing: 0.03em;
  white-space: nowrap;
}

.icon-btn {
  display: inline-flex;
  flex-shrink: 0;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border-radius: 12px;
  color: var(--ink-soft);
  transition:
    background-color 0.2s ease,
    color 0.2s ease,
    transform 0.2s ease;
}

.icon-btn:hover {
  background: rgba(23, 58, 49, 0.07);
  color: var(--ink);
}

.icon-btn:active {
  transform: scale(0.96);
}

.sidebar-close-btn {
  display: none;
}

.new-chat-btn {
  display: flex;
  align-items: center;
  gap: 11px;
  width: 100%;
  height: 52px;
  margin-top: 26px;
  padding: 0 12px;
  border-radius: 16px;
  background: var(--ink);
  color: #fffaf1;
  box-shadow: 0 12px 24px rgba(22, 58, 49, 0.18);
  font-size: 0.93rem;
  font-weight: 650;
  text-align: left;
  transition:
    transform 0.25s ease,
    background-color 0.25s ease,
    box-shadow 0.25s ease;
}

.new-chat-btn:hover {
  transform: translateY(-1px);
  background: var(--ink-soft);
  box-shadow: 0 16px 30px rgba(22, 58, 49, 0.22);
}

.new-chat-btn__icon {
  display: grid;
  flex-shrink: 0;
  place-items: center;
  width: 30px;
  height: 30px;
  border-radius: 10px;
  background: rgba(255, 255, 255, 0.12);
}

.new-chat-btn__spark {
  margin-left: auto;
  color: var(--sun);
}

.history-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 28px 8px 10px;
  color: var(--muted);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.15em;
}

.history-count {
  display: inline-flex;
  justify-content: center;
  min-width: 22px;
  padding: 1px 7px;
  border-radius: 999px;
  background: rgba(23, 58, 49, 0.07);
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0;
}

.history-list {
  flex: 1;
  min-height: 0;
  margin: 0 -6px;
  padding: 0 6px 12px;
  overflow-y: auto;
  scrollbar-color: rgba(22, 58, 49, 0.2) transparent;
  scrollbar-width: thin;
}

.history-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 46px 18px;
  color: var(--muted-light);
  text-align: center;
}

.history-empty p {
  margin-top: 10px;
  color: var(--ink-soft);
  font-size: 0.88rem;
  font-weight: 650;
}

.history-empty span {
  margin-top: 3px;
  font-size: 0.76rem;
}

.thread-item {
  position: relative;
  display: flex;
  align-items: stretch;
  border-radius: 16px;
  transition: background-color 0.18s ease;
}

.thread-item + .thread-item {
  margin-top: 4px;
}

.thread-item:hover {
  background: rgba(23, 58, 49, 0.055);
}

.thread-item.is-active {
  background: #fffdf8;
  box-shadow:
    0 6px 18px rgba(23, 58, 49, 0.06),
    inset 0 0 0 1px rgba(23, 58, 49, 0.07);
}

.thread-item.is-active::before {
  position: absolute;
  top: 18px;
  bottom: 18px;
  left: 0;
  width: 3px;
  border-radius: 999px;
  background: var(--clay);
  content: '';
}

.thread-select {
  display: flex;
  flex: 1;
  flex-direction: column;
  gap: 3px;
  min-width: 0;
  padding: 12px 8px 11px 14px;
  border-radius: 16px;
  text-align: left;
}

.thread-title-row {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

.thread-title {
  overflow: hidden;
  color: var(--ink);
  font-size: 0.88rem;
  font-weight: 650;
  letter-spacing: -0.01em;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.thread-preview {
  display: -webkit-box;
  overflow: hidden;
  color: var(--muted);
  font-size: 0.76rem;
  line-height: 1.5;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 1;
}

.thread-meta {
  margin-top: 1px;
  color: var(--muted-light);
  font-size: 0.66rem;
}

.thread-pending {
  color: var(--clay-deep);
}

.thread-delete {
  display: grid;
  flex: 0 0 30px;
  place-items: center;
  align-self: center;
  width: 30px;
  height: 30px;
  margin-right: 4px;
  border-radius: 10px;
  color: var(--muted-light);
  opacity: 0;
  transition:
    opacity 0.18s ease,
    background-color 0.18s ease,
    color 0.18s ease;
}

.thread-item:hover .thread-delete,
.thread-item.is-active .thread-delete,
.thread-delete:focus-visible {
  opacity: 1;
}

.thread-delete:hover {
  background: #f8e1d7;
  color: var(--clay-deep);
}

.sidebar-foot {
  margin-top: 12px;
  padding-top: 14px;
  border-top: 1px solid var(--line);
}

.demo-note {
  display: flex;
  gap: 10px;
  padding: 12px;
  border-radius: 16px;
  background: rgba(237, 185, 101, 0.14);
  color: var(--ink-soft);
}

.demo-note__icon {
  display: grid;
  flex-shrink: 0;
  place-items: center;
  width: 27px;
  height: 27px;
  border-radius: 9px;
  background: rgba(255, 254, 251, 0.64);
  color: var(--clay-deep);
}

.demo-note strong {
  display: block;
  font-size: 0.76rem;
}

.demo-note p {
  margin-top: 2px;
  color: var(--muted);
  font-size: 0.69rem;
  line-height: 1.55;
}

.sidebar-backdrop {
  display: none;
}

.chat-panel {
  position: relative;
  display: flex;
  flex: 1;
  flex-direction: column;
  min-width: 0;
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.82);
  border-radius: 30px;
  background:
    radial-gradient(1100px 520px at 92% -10%, rgba(237, 185, 101, 0.18), transparent 60%),
    radial-gradient(800px 500px at -5% 110%, rgba(167, 194, 162, 0.2), transparent 65%),
    var(--surface);
  box-shadow: var(--shadow-panel);
}

.chat-header {
  z-index: 2;
  display: flex;
  flex-shrink: 0;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 16px 24px;
  border-bottom: 1px solid var(--line);
  background: rgba(251, 249, 243, 0.72);
  backdrop-filter: blur(12px);
}

.chat-header__left {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.assistant-id {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}

.assistant-id :deep(.assistant-id__mark) {
  width: 36px;
  height: 36px;
}

.assistant-id__copy {
  display: flex;
  flex-direction: column;
  min-width: 0;
  line-height: 1.3;
}

.assistant-id__name {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--ink);
  font-size: 0.94rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  white-space: nowrap;
}

.status-dot {
  position: relative;
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #58a47c;
}

.status-dot::after {
  position: absolute;
  inset: -4px;
  border: 1px solid rgba(88, 164, 124, 0.35);
  border-radius: 50%;
  content: '';
  animation: pulse 2.4s ease-out infinite;
}

.status-dot--checking {
  background: var(--sun);
}

.status-dot--checking::after {
  border-color: rgba(239, 189, 101, 0.42);
}

.status-dot--offline {
  background: #b78775;
}

.status-dot--offline::after {
  border-color: rgba(183, 135, 117, 0.28);
  opacity: 0.5;
  animation: none;
}

.assistant-id__meta {
  overflow: hidden;
  color: var(--muted);
  font-size: 0.7rem;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.chat-header__right {
  display: flex;
  flex-shrink: 0;
  align-items: center;
  gap: 18px;
}

.header-quote {
  color: var(--muted);
  font-family: var(--font-serif);
  font-size: 0.82rem;
  letter-spacing: 0.02em;
}

.new-chat-mini {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 38px;
  padding: 0 15px;
  border: 1px solid var(--line-strong);
  border-radius: 999px;
  background: rgba(255, 254, 251, 0.6);
  color: var(--ink-soft);
  font-size: 0.78rem;
  font-weight: 650;
  transition:
    transform 0.2s ease,
    background-color 0.2s ease,
    border-color 0.2s ease;
}

.new-chat-mini:hover {
  transform: translateY(-1px);
  border-color: rgba(23, 58, 49, 0.32);
  background: #fffefb;
}

.chat-scroll {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  scrollbar-color: rgba(22, 58, 49, 0.22) transparent;
  scrollbar-width: thin;
}

.chat-scroll::-webkit-scrollbar,
.history-list::-webkit-scrollbar {
  width: 8px;
}

.chat-scroll::-webkit-scrollbar-thumb,
.history-list::-webkit-scrollbar-thumb {
  border: 2px solid transparent;
  border-radius: 999px;
  background: rgba(22, 58, 49, 0.2);
  background-clip: padding-box;
}

.welcome {
  position: relative;
  max-width: 1020px;
  margin: 0 auto;
  padding: clamp(40px, 6vh, 74px) clamp(24px, 4vw, 58px) 36px;
}

.welcome-doodle {
  position: absolute;
  top: 40px;
  right: 32px;
  width: 240px;
  color: rgba(22, 58, 49, 0.25);
  pointer-events: none;
}

.welcome-copy {
  position: relative;
  z-index: 1;
  animation: rise 0.55s var(--ease-out) both;
}

.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  color: var(--clay-deep);
  font-size: 0.69rem;
  font-weight: 750;
  letter-spacing: 0.18em;
  text-transform: uppercase;
}

.eyebrow__line {
  width: 26px;
  height: 1px;
  background: currentColor;
  opacity: 0.7;
}

.welcome h1 {
  margin-top: 22px;
  color: var(--ink);
  font-family: var(--font-serif);
  font-size: clamp(3rem, 6.2vw, 5.5rem);
  font-weight: 650;
  letter-spacing: -0.055em;
  line-height: 1.1;
}

.welcome h1 em {
  color: var(--clay);
  font-style: normal;
}

.welcome-lead {
  max-width: 540px;
  margin-top: 22px;
  color: var(--muted);
  font-size: 1.02rem;
  line-height: 1.9;
}

.prompt-section {
  position: relative;
  z-index: 1;
  margin-top: clamp(36px, 5.5vh, 56px);
  animation: rise 0.55s 0.08s var(--ease-out) both;
}

.prompt-section__head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 14px;
  color: var(--ink-soft);
  font-size: 0.76rem;
  font-weight: 650;
  letter-spacing: 0.02em;
}

.prompt-section__hint {
  color: var(--muted-light);
  font-weight: 500;
}

.prompt-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

.prompt-card {
  --tone: var(--clay);
  --tone-soft: var(--clay-soft);
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  min-height: 158px;
  padding: 19px 20px 18px;
  overflow: hidden;
  border: 1px solid rgba(23, 58, 49, 0.08);
  border-radius: 22px;
  background: rgba(255, 254, 251, 0.72);
  box-shadow: 0 8px 20px rgba(23, 58, 49, 0.035);
  text-align: left;
  transition:
    transform 0.3s var(--ease-out),
    box-shadow 0.3s ease,
    border-color 0.3s ease,
    background-color 0.3s ease;
}

.prompt-card::after {
  position: absolute;
  right: -30px;
  bottom: -42px;
  z-index: 0;
  width: 132px;
  height: 132px;
  border-radius: 50%;
  background: var(--tone-soft);
  content: '';
  opacity: 0.75;
  pointer-events: none;
  transition: transform 0.35s var(--ease-out);
}

.prompt-card > * {
  position: relative;
  z-index: 1;
}

.prompt-card--forest {
  --tone: #2c5a4c;
  --tone-soft: var(--sage-soft);
}

.prompt-card--sun {
  --tone: #aa7924;
  --tone-soft: var(--sun-soft);
}

.prompt-card--sky {
  --tone: #3e7c85;
  --tone-soft: var(--sky-soft);
}

.prompt-card:hover {
  transform: translateY(-4px);
  border-color: rgba(23, 58, 49, 0.16);
  background: #fffefb;
  box-shadow: 0 18px 36px rgba(23, 58, 49, 0.09);
}

.prompt-card:hover::after {
  transform: translate(-4px, -4px) scale(1.2);
}

.prompt-card__top {
  display: flex;
  align-items: center;
  gap: 9px;
  width: 100%;
}

.prompt-card__icon {
  display: grid;
  flex-shrink: 0;
  place-items: center;
  width: 38px;
  height: 38px;
  border-radius: 12px;
  background: var(--tone-soft);
  color: var(--tone);
}

.prompt-card__label {
  color: var(--tone);
  font-size: 0.7rem;
  font-weight: 750;
  letter-spacing: 0.08em;
}

.prompt-card__arrow {
  margin-left: auto;
  color: var(--muted-light);
  transition:
    transform 0.25s ease,
    color 0.25s ease;
}

.prompt-card:hover .prompt-card__arrow {
  transform: translate(2px, -2px);
  color: var(--tone);
}

.prompt-card__title {
  margin-top: 21px;
  color: var(--ink);
  font-family: var(--font-serif);
  font-size: 1.25rem;
  font-weight: 650;
  letter-spacing: -0.03em;
  line-height: 1.35;
}

.prompt-card__desc {
  margin-top: 6px;
  padding-right: 28px;
  color: var(--muted);
  font-size: 0.8rem;
  line-height: 1.65;
}

.welcome-note {
  position: relative;
  z-index: 1;
  display: flex;
  align-items: center;
  gap: 7px;
  margin-top: 22px;
  color: var(--muted-light);
  font-size: 0.72rem;
}

.welcome-note svg {
  flex-shrink: 0;
}

.message-list {
  display: flex;
  flex-direction: column;
  gap: 24px;
  width: min(100%, 880px);
  margin: 0 auto;
  padding: 32px 30px 26px;
}

.message {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  animation: rise 0.35s var(--ease-out) both;
}

.message--user {
  justify-content: flex-end;
}

.message__avatar {
  flex: 0 0 36px;
  width: 36px;
  height: 36px;
  margin-top: 24px;
}

.message__avatar :deep(.brand-mark) {
  width: 36px;
  height: 36px;
}

.message__body {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.message--assistant .message__body {
  align-items: flex-start;
  max-width: min(88%, 700px);
}

.message--user .message__body {
  align-items: flex-end;
  max-width: min(78%, 600px);
}

.message__byline {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0 4px 7px;
  color: var(--ink-soft);
  font-size: 0.76rem;
  font-weight: 700;
}

.message__tag {
  padding: 1px 7px;
  border-radius: 999px;
  background: rgba(23, 58, 49, 0.06);
  color: var(--muted);
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.02em;
}

.message--typing .message__tag {
  background: var(--clay-soft);
  color: var(--clay-deep);
}

.message--error .message__tag {
  background: #f8e2d8;
  color: #9f4227;
}

.message--error .message__bubble {
  border-color: rgba(204, 84, 48, 0.22);
  background: #fff8f3;
}

.message--error .message__bubble p {
  color: #8f3d25;
}

.message__bubble {
  padding: 16px 20px 17px;
  border: 1px solid var(--line);
  border-radius: 6px 22px 22px 22px;
  background: rgba(255, 254, 251, 0.9);
  box-shadow: 0 12px 30px rgba(23, 58, 49, 0.045);
}

.message__bubble p {
  margin: 0;
  color: var(--ink-soft);
  font-size: 0.93rem;
  line-height: 1.9;
  overflow-wrap: anywhere;
  white-space: pre-wrap;
}

.message--user .message__bubble {
  border: 0;
  border-radius: 22px 6px 22px 22px;
  background: var(--ink);
  box-shadow: 0 12px 24px rgba(23, 58, 49, 0.16);
}

.message--user .message__bubble p {
  color: #fffaf0;
  font-size: 0.9rem;
  line-height: 1.8;
}

.message__meta {
  display: flex;
  align-items: center;
  gap: 10px;
  min-height: 24px;
  margin: 7px 4px 0;
  color: var(--muted-light);
  font-size: 0.66rem;
}

.copy-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px 7px;
  border-radius: 8px;
  color: var(--muted);
  font-size: 0.66rem;
  transition:
    background-color 0.2s ease,
    color 0.2s ease;
}

.copy-btn:hover {
  background: rgba(23, 58, 49, 0.06);
  color: var(--ink);
}

.typing-bubble {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 48px;
  padding: 0 19px;
  border: 1px solid var(--line);
  border-radius: 6px 22px 22px 22px;
  background: rgba(255, 254, 251, 0.9);
  box-shadow: 0 12px 30px rgba(23, 58, 49, 0.045);
}

.typing-bubble span {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--clay);
  animation: typing 1.15s ease-in-out infinite;
}

.typing-bubble span:nth-child(2) {
  animation-delay: 0.15s;
}

.typing-bubble span:nth-child(3) {
  animation-delay: 0.3s;
}

.composer-area {
  position: relative;
  z-index: 1;
  flex-shrink: 0;
  padding: 8px clamp(16px, 4vw, 40px) 18px;
  background: linear-gradient(180deg, rgba(251, 249, 243, 0), var(--surface) 28%);
}

.composer {
  display: flex;
  align-items: flex-end;
  gap: 10px;
  width: min(100%, 820px);
  margin: 0 auto;
  padding: 9px 10px 9px 20px;
  border: 1px solid rgba(23, 58, 49, 0.14);
  border-radius: 24px;
  background: #fffefb;
  box-shadow:
    0 14px 36px rgba(23, 58, 49, 0.1),
    0 1px 0 rgba(255, 255, 255, 0.9) inset;
  transition:
    border-color 0.2s ease,
    box-shadow 0.2s ease;
}

.composer:focus-within {
  border-color: rgba(222, 108, 68, 0.55);
  box-shadow:
    0 16px 40px rgba(23, 58, 49, 0.12),
    0 0 0 4px rgba(222, 108, 68, 0.09);
}

.composer__input {
  flex: 1;
  min-height: 40px;
  max-height: 152px;
  padding: 9px 0 8px;
  overflow-y: auto;
  border: 0;
  outline: none;
  background: transparent;
  color: var(--ink);
  font-size: 0.91rem;
  line-height: 1.55;
  scrollbar-width: thin;
}

.composer__input::placeholder {
  color: var(--muted-light);
}

.send-btn {
  display: grid;
  flex-shrink: 0;
  place-items: center;
  width: 42px;
  height: 42px;
  border-radius: 14px;
  background: var(--clay);
  color: #fffaf0;
  box-shadow: 0 8px 18px rgba(222, 108, 68, 0.27);
  transition:
    transform 0.2s ease,
    background-color 0.2s ease,
    opacity 0.2s ease;
}

.send-btn:hover:not(:disabled) {
  transform: translateY(-1px);
  background: var(--clay-deep);
}

.send-btn:disabled {
  background: rgba(23, 58, 49, 0.12);
  color: var(--muted-light);
  box-shadow: none;
  opacity: 0.75;
}

.composer-foot {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  width: min(100%, 820px);
  margin: 8px auto 0;
  padding: 0 6px;
  color: var(--muted-light);
  font-size: 0.66rem;
}

.composer-foot kbd {
  padding: 1px 5px;
  border: 1px solid var(--line-strong);
  border-radius: 5px;
  background: rgba(255, 255, 255, 0.48);
  color: var(--muted);
  font-family: inherit;
  font-size: 0.64rem;
}

@keyframes pulse {
  0% {
    opacity: 0.9;
    transform: scale(0.6);
  }

  80%,
  100% {
    opacity: 0;
    transform: scale(1.45);
  }
}

@keyframes rise {
  from {
    opacity: 0;
    transform: translateY(10px);
  }

  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes typing {
  0%,
  60%,
  100% {
    opacity: 0.38;
    transform: translateY(0);
  }

  30% {
    opacity: 1;
    transform: translateY(-4px);
  }
}

@media (hover: none) {
  .thread-delete {
    opacity: 1;
  }
}

@media (max-width: 1220px) {
  .welcome-doodle {
    display: none;
  }

  .header-quote {
    display: none;
  }
}

@media (max-width: 920px) {
  .app-frame {
    gap: 0;
    height: 100dvh;
    padding: 0;
  }

  .sidebar {
    position: fixed;
    top: 0;
    bottom: 0;
    left: 0;
    z-index: 60;
    display: flex;
    width: min(86vw, 320px);
    height: 100dvh;
    border-radius: 0 26px 26px 0;
    box-shadow: 0 20px 70px rgba(9, 27, 22, 0.28);
    transform: translateX(-105%);
    transition: transform 0.32s var(--ease-out);
  }

  .app-frame.is-sidebar-closed .sidebar {
    display: flex;
  }

  .sidebar.is-open {
    transform: translateX(0);
  }

  .sidebar-close-btn {
    display: inline-flex;
  }

  .sidebar-backdrop {
    position: fixed;
    inset: 0;
    z-index: 55;
    display: block;
    background: rgba(11, 31, 26, 0.36);
    backdrop-filter: blur(3px);
  }

  .chat-panel {
    width: 100%;
    height: 100dvh;
    border: 0;
    border-radius: 0;
    box-shadow: none;
  }

  .chat-header {
    padding: 12px 16px;
  }

  .welcome {
    padding: 34px 24px 26px;
  }

  .message-list {
    padding: 24px 18px 20px;
  }

  .message__avatar {
    flex-basis: 32px;
    width: 32px;
    height: 32px;
  }

  .message__avatar :deep(.brand-mark) {
    width: 32px;
    height: 32px;
  }

  .message--assistant .message__body {
    max-width: calc(100% - 44px);
  }

  .message--user .message__body {
    max-width: 88%;
  }

  .composer-area {
    padding: 6px 14px 12px;
  }
}

@media (max-width: 640px) {
  .chat-header {
    gap: 8px;
    padding: 10px 12px;
  }

  .chat-header__left {
    gap: 8px;
  }

  .assistant-id {
    gap: 8px;
  }

  .assistant-id :deep(.assistant-id__mark) {
    width: 32px;
    height: 32px;
  }

  .assistant-id__meta {
    max-width: 142px;
    font-size: 0.64rem;
  }

  .new-chat-mini {
    height: 36px;
    padding: 0 12px;
    font-size: 0.74rem;
  }

  .welcome {
    padding: 26px 18px 20px;
  }

  .eyebrow {
    gap: 8px;
    font-size: 0.62rem;
    letter-spacing: 0.13em;
  }

  .eyebrow__line {
    width: 18px;
  }

  .welcome h1 {
    margin-top: 16px;
    font-size: clamp(2.55rem, 13vw, 3.5rem);
    line-height: 1.12;
  }

  .welcome-lead {
    margin-top: 14px;
    font-size: 0.9rem;
    line-height: 1.75;
  }

  .prompt-section {
    margin-top: 26px;
  }

  .prompt-section__head {
    margin-bottom: 10px;
    font-size: 0.72rem;
  }

  .prompt-grid {
    grid-template-columns: 1fr;
    gap: 10px;
  }

  .prompt-card {
    min-height: 0;
    padding: 14px 16px 14px;
    border-radius: 18px;
  }

  .prompt-card__icon {
    width: 33px;
    height: 33px;
    border-radius: 10px;
  }

  .prompt-card__title {
    margin-top: 12px;
    font-size: 1.08rem;
  }

  .prompt-card__desc {
    margin-top: 3px;
    padding-right: 0;
    font-size: 0.75rem;
    line-height: 1.55;
  }

  .prompt-card__arrow {
    transform: scale(0.92);
  }

  .welcome-note {
    align-items: flex-start;
    margin-top: 16px;
    font-size: 0.66rem;
    line-height: 1.55;
  }

  .message-list {
    gap: 20px;
    padding: 22px 14px 18px;
  }

  .message {
    gap: 9px;
  }

  .message__bubble {
    padding: 13px 16px 14px;
    border-radius: 5px 19px 19px 19px;
  }

  .message__bubble p {
    font-size: 0.88rem;
    line-height: 1.82;
  }

  .message--user .message__bubble p {
    font-size: 0.86rem;
  }

  .message__byline {
    margin-bottom: 6px;
    font-size: 0.72rem;
  }

  .composer-area {
    padding: 6px 12px 10px;
  }

  .composer {
    gap: 8px;
    padding: 8px 8px 8px 15px;
    border-radius: 21px;
  }

  .composer__input {
    min-height: 38px;
    padding: 8px 0 7px;
    font-size: 0.87rem;
  }

  .send-btn {
    width: 40px;
    height: 40px;
    border-radius: 13px;
  }

  .composer-foot {
    margin-top: 7px;
    padding: 0 4px;
    font-size: 0.62rem;
  }

  .composer-foot__note {
    display: none;
  }
}

@media (max-height: 720px) and (min-width: 921px) {
  .welcome {
    padding-top: 32px;
  }

  .welcome h1 {
    font-size: clamp(2.8rem, 5.3vw, 4.7rem);
  }

  .prompt-section {
    margin-top: 30px;
  }
}
</style>
