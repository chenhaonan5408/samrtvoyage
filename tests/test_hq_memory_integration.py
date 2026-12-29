"""HQ MySQL 记忆的真实持久化/重启恢复测试。

本机没有可用 MySQL 时自动跳过；有数据库时使用随机 session/user，并在结束后清理。
"""

from __future__ import annotations

import uuid

import pytest

from hq_agent.memory import HQMemoryStore
from hq_agent.memory_extractor import EntityMention, PreferenceUpdate
from utils.db_pool import get_connection


def _mysql_available() -> bool:
    try:
        connection = get_connection()
        connection.close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _mysql_available(), reason="本地 MySQL 不可用，跳过记忆持久化集成测试")
def test_memory_survives_new_store_instance_and_respects_limits() -> None:
    suffix = uuid.uuid4().hex
    session_id = f"pytest-hq-{suffix}"
    user_id = f"pytest-hq-user-{suffix}"
    store = HQMemoryStore(short_term_limit=10, entity_history_limit=20)
    store.ensure_schema()
    try:
        for index in range(7):
            store.append_exchange(
                session_id, user_id, f"用户消息{index}", f"助手消息{index}"
            )

        mentions = [
            EntityMention(entity_type="city", entity_value=f"测试城市{i:02d}")
            for i in range(25)
        ]
        store.record_entities(session_id, user_id, mentions)

        store.upsert_preferences(
            user_id, [PreferenceUpdate(key="seat_type", value="二等座", source_text="第一次")]
        )
        store.upsert_preferences(
            user_id, [PreferenceUpdate(key="seat_type", value="一等座", source_text="第二次")]
        )

        task = store.create_task_context(
            session_id=session_id,
            user_id=user_id,
            user_input="先查天气，再决定要不要买保险",
            route="planned",
            intents=[{"intent": "weather", "agent": "weather"}],
            agents=["weather", "travel"],
            primary_agent="travel",
            status="running",
        )
        plan = [
            {"id": 1, "agent": "weather", "task": "查天气", "depends_on": []},
            {"id": 2, "agent": "travel", "task": "看天气决定保险", "depends_on": [1]},
        ]
        store.update_task_context(
            task["task_id"],
            status="completed",
            answer="这是持久化的最终答复",
            plan=plan,
            results={"mode": "planned", "ok": True},
        )

        # 新实例不共享任何进程内状态，相当于服务重启后自动从 MySQL 恢复。
        reloaded = HQMemoryStore(short_term_limit=10, entity_history_limit=20)
        snapshot = reloaded.load_snapshot(session_id, user_id)

        assert len(snapshot.messages) == 10
        # 10 条=5 轮（一轮含 user+assistant 两条）；追加第 6、7 轮各淘汰最旧一轮。
        assert snapshot.messages[0]["content"] == "用户消息2"
        assert snapshot.messages[-1]["content"] == "助手消息6"
        assert snapshot.preferences == {"seat_type": "一等座"}
        assert len(snapshot.entities) == 20
        entity_values = {item["entity_value"] for item in snapshot.entities}
        assert "测试城市00" not in entity_values
        assert "测试城市24" in entity_values
        assert snapshot.last_task is not None
        assert snapshot.last_task["task_id"] == task["task_id"]
        assert snapshot.last_task["status"] == "completed"
        assert snapshot.last_task["answer"] == "这是持久化的最终答复"
        assert snapshot.last_task["primary_agent"] == "travel"
        assert snapshot.last_task["plan"] == plan
        assert snapshot.last_task["results"] == {"mode": "planned", "ok": True}
    finally:
        store.delete_session_memories(session_id)
        store.delete_user_preferences(user_id)
