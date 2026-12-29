"""总部 Agent 的 MySQL 持久化记忆。

所有记忆都在每轮调用时从 MySQL 读取，进程内不保留“唯一一份”状态；因此
服务重启（或换另一个进程）后，短期对话、用户偏好、实体历史、最近任务都会
自动恢复。表通过 ``sql/create_hq_agent_tables.sql`` 幂等创建。
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from hq_agent.memory_extractor import EntityMention, PreferenceUpdate
from utils.db_pool import get_connection


class HQMemoryError(RuntimeError):
    """记忆读写失败时可以直接展示的错误。"""


@dataclass
class MemorySnapshot:
    """一轮请求开始前从 MySQL 加载的只读记忆视图。

    Attributes:
        session_id: 当前 A2A context 对应的会话 ID，短期对话/实体/任务按它隔离。
        user_id: 用户 ID；长期偏好按它隔离并可跨会话复用。
        messages: 最近 N 条短期消息，按时间从旧到新，包含 user/assistant 两种角色。
        preferences: ``{偏好 key: 偏好值}``，来自用户级偏好表。
        entities: 最近 N 条不同实体历史，含出现次数，从旧到新。
        last_task: 上一次任务上下文；没有时为 None，用于续聊路由和提示词。
    """

    session_id: str
    user_id: str
    messages: list[dict[str, Any]]
    preferences: dict[str, str]
    entities: list[dict[str, Any]]
    last_task: dict[str, Any] | None


def _json(value: Any) -> str:
    """以紧凑、保留中文的 JSON 写入 MySQL JSON/TEXT 列。"""

    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _decode_json(value: Any, default: Any) -> Any:
    """把数据库中的 JSON 字段还原成 Python 对象；空值或非法 JSON 返回 default。"""

    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _decode_task_row(row: dict[str, Any]) -> dict[str, Any]:
    """把 ``hq_task_contexts`` 的一行还原成运行时字典（JSON 列已解码）。"""

    return {
        "id": row.get("id"),
        "task_id": row.get("task_id"),
        "session_id": row.get("session_id"),
        "user_id": row.get("user_id"),
        "user_input": row.get("user_input"),
        "route": row.get("route"),
        "intents": _decode_json(row.get("intents_json"), []),
        "agents": _decode_json(row.get("agents_json"), []),
        "primary_agent": row.get("primary_agent"),
        "status": row.get("status"),
        "plan": _decode_json(row.get("plan_json"), None),
        "results": _decode_json(row.get("results_json"), None),
        "answer": row.get("answer"),
        "error": row.get("error_text"),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }


class HQMemoryStore:
    """总部 Agent 的 MySQL 记忆仓库，所有方法使用短连接并在用后关闭。

    它管理四类记忆：
    - ``hq_short_term_messages``：每个 session 最近的对话，固定上限；
    - ``hq_user_preferences``：按 user 保存的长期偏好，跨 session 生效；
    - ``hq_entity_history``：每个 session 最近出现过的实体及次数；
    - ``hq_task_contexts``：每轮请求的路由、计划、步骤结果和最终答案。

    表结构只由独立的幂等脚本创建；不会调用会删旧业务表的 ``create_all_tables.sql``。
    """

    def __init__(
        self,
        connection_getter: Callable[[], Any] | None = None,
        *,
        short_term_limit: int | None = None,
        entity_history_limit: int | None = None,
        schema_path: str | Path | None = None,
    ) -> None:
        """配置连接工厂及记忆容量。

        Args:
            connection_getter: 返回 pymysql 连接的工厂，默认取 ``utils.db_pool``；
                单元测试可注入假连接。
            short_term_limit: 每个 session 最多保留的消息条数；默认读环境变量
                ``HQ_SHORT_TERM_LIMIT``，再退回 10。
            entity_history_limit: 每个 session 最多保留的不同实体数；默认读
                ``HQ_ENTITY_HISTORY_LIMIT``，再退回 20。
            schema_path: HQ 建表 SQL 路径；默认只用仓库内独立的 HQ 表脚本。
        """

        self._get_connection = connection_getter or get_connection
        # 以下两个上限是构造时确定并贯穿所有查询的“每会话窗口”，不是全局计数。
        self.short_term_limit = (
            int(short_term_limit)
            if short_term_limit is not None
            else int(os.getenv("HQ_SHORT_TERM_LIMIT", "10"))
        )
        self.entity_history_limit = (
            int(entity_history_limit)
            if entity_history_limit is not None
            else int(os.getenv("HQ_ENTITY_HISTORY_LIMIT", "20"))
        )
        if self.short_term_limit < 1 or self.entity_history_limit < 1:
            raise ValueError("HQ 记忆上限必须为正整数")
        self.schema_path = Path(schema_path) if schema_path else (
            Path(__file__).resolve().parent.parent / "sql" / "create_hq_agent_tables.sql"
        )
        # 进程内缓存“表已初始化”标记；锁保证并发首次请求只执行一次建表。
        self._schema_ready = False
        self._schema_lock = threading.Lock()

    # ------------------------------------------------------------------ schema
    def ensure_schema(self) -> None:
        """幂等创建 HQ 四张表，不触碰旧业务表。

        首次成功后将 ``_schema_ready`` 置为 True；后续调用直接返回。若读取或执行
        SQL 失败会抛 :class:`HQMemoryError`，不会标记成功。
        """

        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            try:
                raw = self.schema_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise HQMemoryError(
                    f"无法读取 HQ 记忆建表脚本：{self.schema_path}"
                ) from exc
            sql_lines = [
                line for line in raw.splitlines() if not line.lstrip().startswith("--")
            ]
            statements = [part.strip() for part in "\n".join(sql_lines).split(";") if part.strip()]
            conn = self._get_connection()
            try:
                with conn.cursor() as cursor:
                    for statement in statements:
                        cursor.execute(statement)
                conn.commit()
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise HQMemoryError("初始化 HQ 记忆数据表失败，请检查 MySQL 连接与权限。") from exc
            finally:
                conn.close()
            self._schema_ready = True

    # ---------------------------------------------------------------- snapshot
    def load_snapshot(self, session_id: str, user_id: str) -> MemorySnapshot:
        """加载一个会话的短期对话、实体、最近任务，以及用户的长期偏好。

        对话取最近 ``short_term_limit`` 条后恢复为时间正序；实体同理。偏好按
        user_id 读取并有意跨越 session；最近任务按该会话最近一次插入的记录取。
        """

        self.ensure_schema()
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT id, role, content, created_at FROM hq_short_term_messages "
                    "WHERE session_id=%s ORDER BY id DESC LIMIT %s",
                    (session_id, self.short_term_limit),
                )
                messages = list(reversed(cursor.fetchall()))

                cursor.execute(
                    "SELECT preference_key, preference_value, updated_at "
                    "FROM hq_user_preferences WHERE user_id=%s "
                    "ORDER BY updated_at ASC, preference_key ASC",
                    (user_id,),
                )
                preferences = {
                    row["preference_key"]: row["preference_value"]
                    for row in cursor.fetchall()
                }

                cursor.execute(
                    "SELECT entity_type, entity_value, occurrences, first_seen_at, last_seen_at "
                    "FROM hq_entity_history WHERE session_id=%s "
                    "ORDER BY last_seen_at DESC, id DESC LIMIT %s",
                    (session_id, self.entity_history_limit),
                )
                entities = list(reversed(cursor.fetchall()))

                cursor.execute(
                    "SELECT * FROM hq_task_contexts WHERE session_id=%s "
                    "ORDER BY id DESC LIMIT 1",
                    (session_id,),
                )
                row = cursor.fetchone()
                last_task = _decode_task_row(row) if row else None
        except Exception as exc:
            raise HQMemoryError("加载 HQ 对话记忆失败，请稍后重试。") from exc
        finally:
            conn.close()
        return MemorySnapshot(
            session_id=session_id,
            user_id=user_id,
            messages=messages,
            preferences=preferences,
            entities=entities,
            last_task=last_task,
        )

    # ---------------------------------------------------------- short-term msg
    def append_exchange(
        self, session_id: str, user_id: str, user_text: str, assistant_text: str
    ) -> None:
        """追加本轮用户与助手两条消息，并立刻裁掉超过上限的最旧对话。

        裁剪以单条消息计数，按自增 id 从旧到新删除，保证每轮成对写入的消息
        在超出窗口时移除旧内容；插入和裁剪在同一事务提交。
        """

        self.ensure_schema()
        now = datetime.now()
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO hq_short_term_messages "
                    "(session_id, user_id, role, content, created_at) VALUES (%s,%s,%s,%s,%s)",
                    [
                        (session_id, user_id, "user", user_text, now),
                        (session_id, user_id, "assistant", assistant_text, now),
                    ],
                )
                cursor.execute(
                    "SELECT id FROM hq_short_term_messages WHERE session_id=%s ORDER BY id ASC",
                    (session_id,),
                )
                ids = [row["id"] for row in cursor.fetchall()]
                excess = len(ids) - self.short_term_limit
                if excess > 0:
                    old_ids = ids[:excess]
                    placeholders = ",".join("%s" for _ in old_ids)
                    cursor.execute(
                        f"DELETE FROM hq_short_term_messages WHERE id IN ({placeholders})",
                        old_ids,
                    )
            conn.commit()
        except Exception as exc:
            try:
                conn.rollback()
            except Exception:
                pass
            raise HQMemoryError("保存 HQ 短期对话记忆失败。") from exc
        finally:
            conn.close()

    # ------------------------------------------------------------- preferences
    def upsert_preferences(
        self, user_id: str, updates: Iterable[PreferenceUpdate]
    ) -> None:
        """按用户保存最新偏好；同一类偏好的新陈述覆盖旧值。

        同一批 updates 内相同 key 只保留最后一个；数据库使用
        ``ON DUPLICATE KEY UPDATE``，因此重复调用不会产生重复偏好行。
        """

        deduped: dict[str, PreferenceUpdate] = {}
        for update in updates:
            if update.key and update.value:
                deduped[update.key] = update
        if not deduped:
            return
        self.ensure_schema()
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                for update in deduped.values():
                    cursor.execute(
                        "INSERT INTO hq_user_preferences "
                        "(user_id, preference_key, preference_value, source_text) "
                        "VALUES (%s,%s,%s,%s) "
                        "ON DUPLICATE KEY UPDATE "
                        "preference_value=VALUES(preference_value), "
                        "source_text=VALUES(source_text), "
                        "updated_at=CURRENT_TIMESTAMP(6)",
                        (
                            user_id,
                            update.key[:64],
                            update.value[:255],
                            (update.source_text or "")[:500],
                        ),
                    )
            conn.commit()
        except Exception as exc:
            try:
                conn.rollback()
            except Exception:
                pass
            raise HQMemoryError("保存用户偏好失败。") from exc
        finally:
            conn.close()

    def list_preferences(self, user_id: str) -> dict[str, str]:
        """单独读取某用户的长期偏好，返回 ``{key: value}``；供诊断和测试使用。"""

        self.ensure_schema()
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT preference_key, preference_value FROM hq_user_preferences "
                    "WHERE user_id=%s ORDER BY updated_at ASC, preference_key ASC",
                    (user_id,),
                )
                return {
                    row["preference_key"]: row["preference_value"]
                    for row in cursor.fetchall()
                }
        finally:
            conn.close()

    # ------------------------------------------------------------ entity memory
    def record_entities(
        self, session_id: str, user_id: str, mentions: Iterable[EntityMention]
    ) -> None:
        """更新实体出现次数/最近时间，并只保留该会话最近 N 条不同实体。

        同一实体重复出现只累加 ``occurrences``、刷新 ``last_seen_at``；同一轮内
        按文本出现顺序递增微秒，确保随后渲染时后面的实体更新。超出上限时从
        最旧的实体开始删除。
        """

        items = list(mentions)
        if not items:
            return
        self.ensure_schema()
        base_time = datetime.now()
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                # 同一轮里后出现的实体使用略晚的微秒，排序稳定；先按原文顺序
                # 记入，保证 prompt 里最后提到的实体排得更新。
                for index, mention in enumerate(items):
                    timestamp = base_time.replace(microsecond=0) + timedelta(
                        microseconds=base_time.microsecond + index
                    )
                    cursor.execute(
                        "INSERT INTO hq_entity_history "
                        "(session_id, user_id, entity_type, entity_value, occurrences, "
                        "first_seen_at, last_seen_at) VALUES (%s,%s,%s,%s,1,%s,%s) "
                        "ON DUPLICATE KEY UPDATE user_id=VALUES(user_id), "
                        "occurrences=occurrences+1, last_seen_at=VALUES(last_seen_at)",
                        (
                            session_id,
                            user_id,
                            mention.entity_type,
                            mention.entity_value,
                            timestamp,
                            timestamp,
                        ),
                    )
                cursor.execute(
                    "SELECT id FROM hq_entity_history WHERE session_id=%s "
                    "ORDER BY last_seen_at DESC, id DESC",
                    (session_id,),
                )
                ids = [row["id"] for row in cursor.fetchall()]
                excess = len(ids) - self.entity_history_limit
                if excess > 0:
                    old_ids = ids[-excess:]
                    placeholders = ",".join("%s" for _ in old_ids)
                    cursor.execute(
                        f"DELETE FROM hq_entity_history WHERE id IN ({placeholders})",
                        old_ids,
                    )
            conn.commit()
        except Exception as exc:
            try:
                conn.rollback()
            except Exception:
                pass
            raise HQMemoryError("保存实体历史失败。") from exc
        finally:
            conn.close()

    # ------------------------------------------------------------ task context
    def create_task_context(
        self,
        *,
        session_id: str,
        user_id: str,
        user_input: str,
        route: str,
        intents: list[dict[str, Any]],
        agents: list[str],
        primary_agent: str | None = None,
        status: str = "running",
        plan: list[dict[str, Any]] | None = None,
        results: Any = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """插入一条状态为 running 的任务上下文并读回。

        Args:
            route: 路由模式字符串；其余 ``intents``/``agents``/``plan``/``results``
                会序列化成 JSON，供提示词和故障排查使用。
            task_id: 外部可指定任务 ID；未指定则生成 uuid hex。

        Returns:
            读回的完整任务字典，包含已解码的 plan/results。写入失败抛
            :class:`HQMemoryError`。
        """

        self.ensure_schema()
        identifier = task_id or uuid.uuid4().hex
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO hq_task_contexts "
                    "(task_id, session_id, user_id, user_input, route, intents_json, "
                    "agents_json, primary_agent, status, plan_json, results_json) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (
                        identifier,
                        session_id,
                        user_id,
                        user_input,
                        route,
                        _json(intents),
                        _json(agents),
                        primary_agent,
                        status,
                        _json(plan) if plan is not None else None,
                        _json(results) if results is not None else None,
                    ),
                )
            conn.commit()
        except Exception as exc:
            try:
                conn.rollback()
            except Exception:
                pass
            raise HQMemoryError("创建 HQ 任务上下文失败。") from exc
        finally:
            conn.close()
        task = self.get_task_context(identifier)
        if task is None:
            raise HQMemoryError("创建 HQ 任务上下文后未能读回。")
        return task

    def update_task_context(self, task_id: str, **fields: Any) -> dict[str, Any] | None:
        """更新任务上下文中允许动态变化的字段并读回最新值。

        支持 ``status``/``answer``/``primary_agent`` 和 JSON 列 ``plan``/``results``，
        以及数据库列 ``error_text`` 对应的参数名 ``error``。未知字段直接抛
        ``ValueError``，不拼接任意列名，防止 SQL 注入。
        """

        column_map = {
            "status": "status",
            "answer": "answer",
            "primary_agent": "primary_agent",
        }
        assignments: list[str] = []
        params: list[Any] = []
        for field, value in fields.items():
            if field in column_map:
                assignments.append(f"{column_map[field]}=%s")
                params.append(value)
            elif field == "plan":
                assignments.append("plan_json=%s")
                params.append(_json(value) if value is not None else None)
            elif field == "results":
                assignments.append("results_json=%s")
                params.append(_json(value) if value is not None else None)
            elif field == "error":
                assignments.append("error_text=%s")
                params.append(value)
            else:
                raise ValueError(f"不支持更新的任务上下文字段：{field}")
        if not assignments:
            return self.get_task_context(task_id)
        self.ensure_schema()
        params.append(task_id)
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "UPDATE hq_task_contexts SET "
                    + ", ".join(assignments)
                    + ", updated_at=CURRENT_TIMESTAMP(6) WHERE task_id=%s",
                    params,
                )
            conn.commit()
        except Exception as exc:
            try:
                conn.rollback()
            except Exception:
                pass
            raise HQMemoryError("更新 HQ 任务上下文失败。") from exc
        finally:
            conn.close()
        return self.get_task_context(task_id)

    def get_task_context(self, task_id: str) -> dict[str, Any] | None:
        """按 task_id 读取一条任务上下文；不存在返回 None。"""

        self.ensure_schema()
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT * FROM hq_task_contexts WHERE task_id=%s LIMIT 1",
                    (task_id,),
                )
                row = cursor.fetchone()
                return _decode_task_row(row) if row else None
        finally:
            conn.close()

    # ---------------------------------------------------------------- cleanup
    def delete_session_memories(self, session_id: str) -> None:
        """仅用于测试或用户显式清理会话；偏好（按用户）不在此删除。"""

        self.ensure_schema()
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                for table in (
                    "hq_short_term_messages",
                    "hq_entity_history",
                    "hq_task_contexts",
                ):
                    cursor.execute(f"DELETE FROM {table} WHERE session_id=%s", (session_id,))
            conn.commit()
        finally:
            conn.close()

    def delete_user_preferences(self, user_id: str) -> None:
        """仅用于测试清理；生产删除偏好应单独设计确认流程。"""

        self.ensure_schema()
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute("DELETE FROM hq_user_preferences WHERE user_id=%s", (user_id,))
            conn.commit()
        finally:
            conn.close()


__all__ = ["HQMemoryError", "HQMemoryStore", "MemorySnapshot"]
