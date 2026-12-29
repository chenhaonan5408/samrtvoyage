"""HQ HTTP 聊天接口的离线测试；通过假 runtime 验证协议与错误映射。"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from hq_agent.agent import HQAgentError, MAX_USER_TEXT_CHARS
from hq_agent.http_server import DEFAULT_CORS_ORIGINS, build_app


class FakeRuntime:
    """记录调用参数并按需返回值或抛异常的假 HQ runtime。"""

    def __init__(self, reply: str = "来自假 HQ 的回复", error: Exception | None = None):
        self.reply = reply
        self.error = error
        self.calls: list[tuple[str, str, str]] = []

    async def ainvoke(
        self, user_text: str, session_id: str = "default", user_id: str = "default"
    ) -> str:
        self.calls.append((user_text, session_id, user_id))
        if self.error:
            raise self.error
        return self.reply


def _payload(**overrides: Any) -> dict[str, Any]:
    payload = {
        "message": "明天北京天气怎么样？",
        "session_id": "session-1",
        "user_id": "web-user-1",
    }
    payload.update(overrides)
    return payload


def test_health_returns_service_status_without_calling_runtime() -> None:
    runtime = FakeRuntime()
    with TestClient(build_app(runtime=runtime)) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "smartvoyage-hq-http"}
    assert runtime.calls == []


def test_chat_forwards_trimmed_payload_and_returns_hq_reply() -> None:
    runtime = FakeRuntime(reply="明天北京晴，气温 -6～4℃，注意防风。")
    with TestClient(build_app(runtime=runtime)) as client:
        response = client.post(
            "/api/chat",
            json=_payload(
                message="  明天北京天气怎么样？  ",
                session_id="  session-1  ",
                user_id="  web-user-1  ",
            ),
        )

    assert response.status_code == 200
    assert response.json() == {
        "reply": "明天北京晴，气温 -6～4℃，注意防风。",
        "session_id": "session-1",
        "user_id": "web-user-1",
    }
    assert runtime.calls == [("明天北京天气怎么样？", "session-1", "web-user-1")]


@pytest.mark.parametrize(
    "overrides",
    [
        {"message": "   "},
        {"message": "x" * (MAX_USER_TEXT_CHARS + 1)},
        {"session_id": ""},
        {"session_id": "s" * 129},
        {"user_id": ""},
        {"user_id": "u" * 129},
        {"message": None},
        {"session_id": None},
    ],
)
def test_chat_rejects_invalid_or_missing_payload_without_calling_runtime(
    overrides: dict[str, Any],
) -> None:
    runtime = FakeRuntime()
    payload = _payload(**overrides)

    with TestClient(build_app(runtime=runtime)) as client:
        response = client.post("/api/chat", json=payload)

    assert response.status_code == 422
    assert runtime.calls == []


@pytest.mark.parametrize("missing_field", ["message", "session_id", "user_id"])
def test_chat_rejects_missing_required_field(missing_field: str) -> None:
    runtime = FakeRuntime()
    payload = _payload()
    payload.pop(missing_field)

    with TestClient(build_app(runtime=runtime)) as client:
        response = client.post("/api/chat", json=payload)

    assert response.status_code == 422
    assert runtime.calls == []


def test_chat_maps_hq_agent_error_to_safe_503() -> None:
    runtime = FakeRuntime(error=HQAgentError("内部数据库连接串敏感细节"))
    with TestClient(build_app(runtime=runtime)) as client:
        response = client.post("/api/chat", json=_payload())

    assert response.status_code == 503
    assert response.json() == {"detail": "HQ Agent 暂时不可用，请稍后重试。"}
    assert "敏感" not in response.text
    assert len(runtime.calls) == 1


def test_chat_maps_unexpected_error_to_safe_500(caplog: pytest.LogCaptureFixture) -> None:
    runtime = FakeRuntime(error=RuntimeError("内部异常细节"))
    with TestClient(build_app(runtime=runtime)) as client, caplog.at_level("ERROR"):
        response = client.post("/api/chat", json=_payload())

    assert response.status_code == 500
    assert response.json() == {"detail": "HQ Agent 处理请求失败，请稍后重试。"}
    assert "内部异常细节" not in response.text
    assert "未处理异常" in caplog.text


def test_chat_maps_empty_reply_to_502() -> None:
    runtime = FakeRuntime(reply="   ")
    with TestClient(build_app(runtime=runtime)) as client:
        response = client.post("/api/chat", json=_payload())

    assert response.status_code == 502
    assert response.json() == {"detail": "HQ Agent 暂时没有返回内容，请稍后重试。"}


def test_cors_allows_local_vite_origins_and_rejects_unknown_origin() -> None:
    runtime = FakeRuntime()
    app = build_app(runtime=runtime)
    with TestClient(app) as client:
        for origin in DEFAULT_CORS_ORIGINS:
            preflight = client.options(
                "/api/chat",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers["access-control-allow-origin"] == origin

        denied = client.options(
            "/api/chat",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert denied.status_code == 400
        assert "access-control-allow-origin" not in denied.headers


def test_custom_cors_origins_replace_defaults() -> None:
    runtime = FakeRuntime()
    app = build_app(runtime=runtime, cors_origins=["https://app.example/"])

    with TestClient(app) as client:
        allowed = client.options(
            "/api/chat",
            headers={
                "Origin": "https://app.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        default_origin = client.options(
            "/api/chat",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://app.example"
    assert default_origin.status_code == 400
