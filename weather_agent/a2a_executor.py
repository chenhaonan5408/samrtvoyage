"""A2A AgentExecutor：把 A2A 消息转成 LangChain 天气 Agent 的一轮对话。"""

from __future__ import annotations

import logging

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks.task_updater import TaskUpdater
from a2a.types import (
    Part,
    Task,
    TaskState,
    TaskStatus,
)

from weather_agent.agent import WeatherAgentError, WeatherAgentRuntime

logger = logging.getLogger(__name__)


class WeatherAgentExecutor(AgentExecutor):
    """每次 A2A message/send 执行一轮天气对话。

    A2A 的 task 用于一次消息交换，context_id 用于多轮会话；这里把 context_id
    作为 LangGraph 的 thread_id，所以上一轮反问城市后，下一轮只回复城市名也能接上。
    """

    def __init__(self, runtime: WeatherAgentRuntime) -> None:
        """保存运行时，并建立本执行器当前未结束的 ``task_id`` 集合。"""

        self.runtime = runtime
        # _running_tasks 用来识别取消后的迟到结果，避免继续向已取消任务写事件。
        self._running_tasks: set[str] = set()

    async def execute(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """执行一次 A2A 任务：提交 → 工作中 → 完成/失败，并把答复写入 artifact。

        ``context_id`` 被传给运行时作为多轮对话的 thread_id；``task_id`` 用于
        事件更新和取消判断。A2A 正常业务错误写为 failed 任务，不让异常穿透。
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
                    parts=[Part(text="正在查询天气，请稍候…")]
                )
            )
            answer = await self.runtime.ainvoke(
                context.get_user_input(), context_id
            )
            if task_id not in self._running_tasks:
                return
            await updater.add_artifact(
                parts=[Part(text=answer)],
                name="response",
                last_chunk=True,
            )
            await updater.complete()
        except WeatherAgentError as exc:
            logger.warning("Weather A2A task failed: %s", exc)
            if task_id in self._running_tasks:
                await updater.failed(
                    message=updater.new_agent_message(parts=[Part(text=str(exc))])
                )
        except Exception:
            logger.exception("Unexpected error while executing weather A2A task")
            if task_id in self._running_tasks:
                await updater.failed(
                    message=updater.new_agent_message(
                        parts=[Part(text="天气助手处理请求时发生未知错误，请稍后重试。")]
                    )
                )
        finally:
            self._running_tasks.discard(task_id)

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        """取消任务：把 task_id 移出运行集合，并向 A2A 事件队列发布 canceled。"""

        task_id = context.task_id
        if task_id:
            self._running_tasks.discard(task_id)
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=task_id or "",
            context_id=context.context_id or "",
        )
        await updater.cancel()
