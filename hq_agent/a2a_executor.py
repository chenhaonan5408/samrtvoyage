"""A2A AgentExecutor：把 A2A 消息交给 SmartVoyage 总部 Agent。"""

from __future__ import annotations

import logging
import os
from typing import Any

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks.task_updater import TaskUpdater
from a2a.types import Part, Task, TaskState, TaskStatus

from hq_agent.agent import HQAgentError, HQAgentRuntime

logger = logging.getLogger(__name__)


def _user_id_from_context(context: RequestContext) -> str:
    """优先从 A2A Message.metadata['user_id'] 取用户标识，否则用默认用户。

    同一个 ``user_id`` 跨 A2A context/session 共享长期偏好；短线对话、实体
    历史和任务上下文按 context_id 隔离。
    """

    default = os.getenv("HQ_DEFAULT_USER_ID", "default")
    message = getattr(context, "message", None)
    metadata = getattr(message, "metadata", None)
    fields = getattr(metadata, "fields", None)
    if fields and "user_id" in fields:
        value: Any = fields["user_id"]
        candidate = getattr(value, "string_value", "") or ""
        if candidate.strip():
            return candidate.strip()[:128]
    return default


class HQAgentExecutor(AgentExecutor):
    """把一次 A2A ``message/send`` 转成一轮总部调度，并维护任务事件流。

    执行顺序：发 submitted 事件 → 发 working 事件 → 调用 ``HQAgentRuntime.ainvoke``
    → 把答案写入名为 ``response`` 的 artifact → 标记 completed。``_running_tasks``
    只保存本执行器正在处理的任务 ID，用来避免取消后继续向事件队列发结果。
    """

    def __init__(self, runtime: HQAgentRuntime) -> None:
        """注入负责实际路由/记忆/子代理调用的 runtime，并初始化任务集合。"""

        self.runtime = runtime
        self._running_tasks: set[str] = set()

    async def execute(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """执行一条 A2A 请求并把最终答案或失败状态写回事件队列。

        重要变量：
        - ``task_id``：本次 A2A 任务 ID，用于 updater、取消检查和事件流。
        - ``context_id``：A2A 的会话标识，直接作为总部短期记忆的 session_id；
          同一会话中的多轮请求由此命中相同对话/实体历史。
        - ``_user_id_from_context(context)``：用于用户级长期偏好的 user_id。

        缺少必要的 A2A 标识时直接忽略；``HQAgentError`` 与未知异常分别转成
        failed 事件。请求在取消后仍可能继续在后台收尾，但不会再发布结果。
        """

        user_message = context.message
        task_id = context.task_id
        context_id = context.context_id
        if not user_message or not task_id or not context_id:
            logger.warning("Ignoring A2A request with missing message/task_id/context_id")
            return

        self._running_tasks.add(task_id)
        await event_queue.enqueue_event(
            Task(
                id=task_id,
                context_id=context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                history=[user_message],
            )
        )
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=task_id,
            context_id=context_id,
        )
        try:
            await updater.start_work(
                message=updater.new_agent_message(
                    parts=[Part(text="总部正在理解您的需求并分配合适的专员，请稍候…")]
                )
            )
            answer = await self.runtime.ainvoke(
                context.get_user_input(),
                session_id=context_id,
                user_id=_user_id_from_context(context),
            )
            if task_id not in self._running_tasks:
                return
            await updater.add_artifact(
                parts=[Part(text=answer)],
                name="response",
                last_chunk=True,
            )
            await updater.complete()
        except HQAgentError as exc:
            logger.warning("HQ A2A task failed: %s", exc)
            if task_id in self._running_tasks:
                await updater.failed(
                    message=updater.new_agent_message(parts=[Part(text=str(exc))])
                )
        except Exception:
            logger.exception("Unexpected error while executing HQ A2A task")
            if task_id in self._running_tasks:
                await updater.failed(
                    message=updater.new_agent_message(
                        parts=[Part(text="总部处理请求时发生未知错误，请稍后重试。")]
                    )
                )
        finally:
            self._running_tasks.discard(task_id)

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """响应 A2A 取消请求：从运行集合移除任务并发 cancelled 状态。

        这只阻止该任务后续写入事件，当前已在等待的 LLM/子代理协程不会被强制
        终止；若要释放资源，需要在 runtime 层另行取消 asyncio 任务。
        """

        task_id = context.task_id
        if task_id:
            self._running_tasks.discard(task_id)
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=task_id or "",
            context_id=context.context_id or "",
        )
        await updater.cancel()


__all__ = ["HQAgentExecutor"]
