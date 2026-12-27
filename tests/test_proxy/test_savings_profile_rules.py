"""Per-request savings profiles chosen by API key or header (#5268)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.agent_savings import (  # noqa: E402
    RequestSavingsProfile,
    keep_request_savings_profile,
    proxy_pipeline_kwargs,
    request_savings_profile,
    savings_env,
    use_request_savings_profile,
)
from headroom.cache.prefix_replay import replay_scope  # noqa: E402
from headroom.cache.prefix_tracker import SessionTrackerStore  # noqa: E402
from headroom.proxy import server  # noqa: E402
from headroom.proxy.background_compression import BackgroundCompressor  # noqa: E402
from headroom.proxy.handlers.openai import _openai_responses_unit_cache_key  # noqa: E402
from headroom.proxy.savings_profile_rules import (  # noqa: E402
    SavingsProfileMiddleware,
    SavingsProfileSelector,
    parse_savings_profile_rules,
)
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402
from headroom.transforms.compression_units import (  # noqa: E402
    CompressionUnit,
    find_content_router,
)
from headroom.transforms.content_router import (  # noqa: E402
    _config_namespace,
    read_protection_enabled,
)

KEY = "sk-team-a-0123456789"
KEY_SHA256 = hashlib.sha256(KEY.encode()).hexdigest()
PROFILE_ENV_KEYS = (
    "HEADROOM_DEDUPE",
    "HEADROOM_LOSSLESS_THEN_LOSSY",
    "HEADROOM_MIN_CHARS_FOR_BLOCK",
    "HEADROOM_PROTECT_READS",
    "HEADROOM_TOOL_SEARCH",
)


@pytest.fixture(autouse=True)
def _no_ambient_profile_env(monkeypatch):
    for key in (*PROFILE_ENV_KEYS, "HEADROOM_COMPRESS_USER_MESSAGES"):
        monkeypatch.delenv(key, raising=False)


def _rules(*entries: dict) -> tuple:
    rules = parse_savings_profile_rules(json.dumps(entries))
    assert len(rules) == len(entries)
    return rules


def _profile(name: str) -> RequestSavingsProfile:
    return RequestSavingsProfile.resolve(name, seeded_env_keys=frozenset())


def _select(rules: tuple, headers: dict[str, str], query: bytes = b"") -> str | None:
    """Name of the profile the rules pick for a request, None for the default."""
    selector = SavingsProfileSelector(
        rules, {rule.profile: _profile(rule.profile) for rule in rules}
    )
    selected = selector.select(
        {
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "query_string": query,
        }
    )
    return selected.name if selected else None


# --- parsing ---------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "  ", "not json", "{}", '"coding"'])
def test_unusable_config_means_no_rules(raw):
    assert parse_savings_profile_rules(raw) == ()


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ("coding", "is not an object"),
        ({"headers": {"x-team": "a"}}, "needs a 'profile'"),
        ({"profile": "codng", "headers": {"x-team": "a"}}, "needs a 'profile'"),
        ({"profile": "coding"}, "has no condition"),
        ({"profile": "coding", "headers": {}}, "has no condition"),
        ({"profile": "coding", "header": {"x-team": "a"}}, "unknown key(s) ['header']"),
        ({"profile": "coding", "headers": ["x-team"]}, "not an object"),
        ({"profile": "coding", "headers": {"x-team": []}}, "non-empty"),
        ({"profile": "coding", "headers": {"x-team": 3}}, "non-empty"),
        ({"profile": "coding", "headers": {"x-team": "a"}, "api_key_sha256": []}, "non-empty"),
        ({"profile": "coding", "headers": {"x-team": "a"}, "name": 3}, "'name'"),
    ],
)
def test_malformed_rule_is_skipped_and_the_rest_still_apply(entry, reason, caplog):
    good = {"profile": "general", "headers": {"x-team": "b"}}
    with caplog.at_level(logging.WARNING):
        rules = parse_savings_profile_rules(json.dumps([entry, good]))
    assert [rule.profile for rule in rules] == ["general"]
    assert reason in caplog.text


@pytest.mark.parametrize(
    "entry",
    [
        {"profile": "coding", "headers": {"Authorization": f"Bearer {KEY}"}},
        {"profile": "coding", "headers": {"x-api-key": KEY}},
        {"profile": "coding", "api_key_sha256": KEY},
    ],
)
def test_a_raw_key_in_a_rule_is_refused_and_never_logged(entry, caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_savings_profile_rules(json.dumps([entry])) == ()
    assert "api_key_sha256" in caplog.text
    assert KEY not in caplog.text


# --- matching --------------------------------------------------------------


def test_header_pattern_ignores_case():
    rules = _rules({"profile": "coding", "headers": {"User-Agent": "Harness*"}})
    assert _select(rules, {"user-agent": "harness/2.1 linux"}) == "coding"
    assert _select(rules, {"user-agent": "curl/8"}) is None
    assert _select(rules, {}) is None


def test_any_pattern_may_match_but_every_header_must():
    rules = _rules(
        {"profile": "coding", "headers": {"user-agent": ["codex*", "claude*"], "x-team": "core"}}
    )
    assert _select(rules, {"user-agent": "claude-cli/2", "x-team": "core"}) == "coding"
    assert _select(rules, {"user-agent": "claude-cli/2"}) is None
    assert _select(rules, {"user-agent": "claude-cli/2", "x-team": "web"}) is None


@pytest.mark.parametrize(
    ("headers", "query"),
    [
        ({"x-api-key": KEY}, b""),
        ({"api-key": KEY}, b""),
        ({"x-goog-api-key": KEY}, b""),
        ({"authorization": f"Bearer {KEY}"}, b""),
        ({"authorization": f"bearer {KEY}"}, b""),
        ({}, b"alt=sse&key=" + KEY.encode()),
    ],
)
def test_api_key_matches_wherever_the_provider_puts_it(headers, query):
    rules = _rules({"profile": "agent-90", "api_key_sha256": KEY_SHA256.upper()})
    assert _select(rules, headers, query) == "agent-90"


def test_other_keys_do_not_match():
    rules = _rules({"profile": "agent-90", "api_key_sha256": [KEY_SHA256]})
    assert _select(rules, {"x-api-key": KEY + "x"}) is None
    assert _select(rules, {"authorization": f"Basic {KEY}"}) is None
    assert _select(rules, {}) is None


def test_key_and_header_conditions_are_both_required():
    rules = _rules({"profile": "general", "api_key_sha256": KEY_SHA256, "headers": {"x-team": "a"}})
    assert _select(rules, {"x-api-key": KEY, "x-team": "a"}) == "general"
    assert _select(rules, {"x-api-key": KEY}) is None
    assert _select(rules, {"x-team": "a"}) is None


def test_first_match_wins():
    rules = _rules(
        {"profile": "general", "headers": {"x-team": "a"}},
        {"profile": "agent-90", "headers": {"x-team": "*"}},
    )
    assert _select(rules, {"x-team": "a"}) == "general"
    assert _select(rules, {"x-team": "b"}) == "agent-90"


# --- binding ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        ({"type": "http", "method": "POST"}, "general"),
        ({"type": "websocket"}, "general"),
        ({"type": "http", "method": "GET"}, None),
        ({"type": "lifespan"}, None),
    ],
)
async def test_middleware_binds_model_traffic_only(scope, expected):
    seen = []

    async def app(scope, receive, send):
        seen.append(request_savings_profile())

    selector = SavingsProfileSelector(
        _rules({"profile": "general", "headers": {"x-team": "*"}}), {"general": _profile("general")}
    )
    await SavingsProfileMiddleware(app, selector=selector)(
        {**scope, "headers": [(b"x-team", b"a")]}, None, None
    )
    assert [profile and profile.name for profile in seen] == [expected]
    assert request_savings_profile() is None


async def test_concurrent_requests_do_not_share_a_profile():
    async def request(name):
        with use_request_savings_profile(_profile(name)):
            await asyncio.sleep(0)
            return proxy_pipeline_kwargs(None)["min_tokens_to_compress"]

    assert await asyncio.gather(*map(request, ["coding", "balanced", "general"])) == [10, 250, 25]


def test_profile_replaces_seeded_env_but_not_an_operator_override(monkeypatch):
    # The coding profile seeds all of these on; the operator only set DEDUPE.
    for key in PROFILE_ENV_KEYS:
        monkeypatch.setenv(key, "1")
    seeded = frozenset(PROFILE_ENV_KEYS) - {"HEADROOM_DEDUPE"}
    assert read_protection_enabled()

    with use_request_savings_profile(
        RequestSavingsProfile.resolve("balanced", seeded_env_keys=seeded)
    ):
        assert savings_env("HEADROOM_DEDUPE") == "1"
        assert savings_env("HEADROOM_TOOL_SEARCH", "1") == "0"
        assert not read_protection_enabled()
        # balanced pins no block floor, so coding's must not show through.
        assert "min_chars_for_block_compression" not in proxy_pipeline_kwargs(None)
    assert read_protection_enabled()


async def test_background_compression_keeps_the_request_profile():
    async def run_in_executor(fn):
        return fn()

    stored = []
    compressor = BackgroundCompressor(run_in_executor)
    await compressor.start()
    try:
        with use_request_savings_profile(_profile("general")):
            compressor.enqueue("a", request_savings_profile, stored.append)
        compressor.enqueue("b", request_savings_profile, stored.append)
        await compressor._queue.join()
    finally:
        await compressor.stop()
    assert [profile and profile.name for profile in stored] == ["general", None]


def test_deferred_call_is_untouched_without_a_profile():
    def fn():
        return 1

    assert keep_request_savings_profile(fn) is fn


def test_shared_caches_are_split_by_profile():
    unit = CompressionUnit(
        text="x" * 600,
        provider="openai",
        endpoint="responses",
        role="tool",
        item_type="function_call_output",
    )
    messages = [{"role": "system", "content": "s"}]
    request = SimpleNamespace(headers={})
    store = SessionTrackerStore()

    def keys():
        return (
            _openai_responses_unit_cache_key(unit, model="gpt-5"),
            replay_scope("tenant", "anthropic", "m", {}),
            store.compute_session_id(request, "m", messages),
            _config_namespace(server.ContentRouterConfig()),
        )

    default = keys()
    with use_request_savings_profile(_profile("coding")):
        coding = keys()
    with use_request_savings_profile(_profile("balanced")):
        balanced = keys()
    for values in zip(default, coding, balanced):
        assert len(set(values)) == 3
    assert keys() == default


# --- proxy -----------------------------------------------------------------

RULES = (
    {"name": "harness", "profile": "coding", "headers": {"user-agent": "harness*"}},
    {"name": "batch-key", "profile": "agent-90", "api_key_sha256": KEY_SHA256},
    {"name": "own", "profile": "balanced", "headers": {"user-agent": "own*"}},
)


def _app(*rules: dict, **overrides):
    return create_app(
        ProxyConfig(
            **{
                "savings_profile": "balanced",
                "savings_profile_rules": _rules(*rules),
                "cache_enabled": False,
                "rate_limit_enabled": False,
                "cost_tracking_enabled": False,
                **overrides,
            }
        )
    )


def test_each_profile_gets_a_router_with_its_own_settings():
    proxy = _app(*RULES).state.proxy
    base = find_content_router(proxy.anthropic_pipeline)
    # A rule naming the proxy's own profile needs no second pipeline.
    assert sorted(proxy._profile_pipelines) == ["agent-90", "coding"]

    routers = {}
    for name in proxy._profile_pipelines:
        with use_request_savings_profile(_profile(name)):
            routers[name] = find_content_router(proxy.anthropic_pipeline)
            assert find_content_router(proxy.openai_pipeline) is routers[name]
            derived = find_content_router(proxy._no_ccr_pipeline())
            assert derived.config.skip_user_messages is False

    assert not base._cross_turn_dedup_enabled and base.config.skip_user_messages
    assert routers["coding"]._cross_turn_dedup_enabled
    assert routers["coding"]._lossless_then_lossy
    assert routers["coding"].config.skip_user_messages is False
    assert not routers["agent-90"]._cross_turn_dedup_enabled
    assert routers["agent-90"].config.smart_crusher_max_items_after_crush == 8
    assert routers["agent-90"].config.smart_crusher_with_compaction is False
    assert find_content_router(proxy.anthropic_pipeline) is base


def test_no_rules_adds_nothing():
    app = _app()
    assert app.state.proxy.savings_profile_selector is None
    assert app.state.proxy._profile_pipelines == {}
    assert SavingsProfileMiddleware not in [layer.cls for layer in app.user_middleware]


def test_compress_endpoint_output_follows_the_rule():
    rows = [{"id": i, "status": "ok", "region": "eu-west-1"} for i in range(200)]
    body = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": json.dumps(rows)},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Which rows failed?"},
        ],
    }
    with TestClient(
        _app(*RULES), base_url="http://127.0.0.1", client=("127.0.0.1", 5000)
    ) as client:

        def saved(headers):
            response = client.post("/v1/compress", json=body, headers=headers)
            assert response.status_code == 200, response.text
            return response.json()["tokens_saved"]

        # balanced leaves user messages alone; coding compresses them.
        assert saved({"user-agent": "curl/8"}) == 0
        assert saved({"user-agent": "Harness/1.0"}) > 0
        assert saved({"user-agent": "own/1"}) == 0
        assert saved({"user-agent": "curl/8"}) == 0

        config = client.get("/stats", headers={"user-agent": "harness"}).json()["config"]
    assert config["savings_profile"] == "balanced"
    assert config["compress_user_messages"] is False
    assert config["savings_profile_rules"] == [
        {"name": "harness", "profile": "coding", "matched_requests": 1},
        {"name": "batch-key", "profile": "agent-90", "matched_requests": 0},
        {"name": "own", "profile": "balanced", "matched_requests": 1},
    ]


def _record_applies(proxy) -> list[tuple[str, int]]:
    """Replace every pipeline's apply; records (pipeline's profile, min_tokens)."""
    calls: list[tuple[str, int]] = []

    def recorder(name):
        def apply(**kwargs):
            calls.append((name, kwargs["min_tokens_to_compress"]))
            return SimpleNamespace(
                messages=kwargs["messages"],
                transforms_applied=[],
                timing={},
                tokens_before=4000,
                tokens_after=4000,
                waste_signals=None,
            )

        return apply

    for name, pair in {
        "default": (proxy.anthropic_pipeline, proxy.openai_pipeline),
        **proxy._profile_pipelines,
    }.items():
        for pipeline in pair:
            pipeline.apply = recorder(name)
    return calls


@pytest.mark.parametrize("mode", ["token", "cache"])
@pytest.mark.parametrize(
    ("path", "body", "reply"),
    [
        (
            "/v1/messages",
            {"model": "claude-sonnet-4-5", "max_tokens": 10},
            {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 5, "output_tokens": 1},
            },
        ),
        (
            "/v1/chat/completions",
            {"model": "gpt-4o"},
            {
                "id": "c",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        ),
    ],
)
def test_provider_routes_use_the_selected_pipeline(path, body, reply, mode):
    upstream = MagicMock(status_code=200, headers={"content-type": "application/json"})
    upstream.content = json.dumps(reply).encode()
    upstream.text = json.dumps(reply)
    upstream.json.return_value = reply
    body = {**body, "messages": [{"role": "user", "content": "word " * 4000}]}

    with TestClient(_app(*RULES, mode=mode)) as client:
        proxy = client.app.state.proxy
        proxy._retry_request = AsyncMock(return_value=upstream)
        calls = _record_applies(proxy)
        for headers, expected in (
            ({"user-agent": "curl/8", "authorization": "Bearer other"}, ("default", 250)),
            ({"user-agent": "harness/1", "authorization": "Bearer other"}, ("coding", 10)),
            ({"user-agent": "curl/8", "authorization": f"Bearer {KEY}"}, ("agent-90", 120)),
        ):
            calls.clear()
            response = client.post(path, json=body, headers=headers)
            assert response.status_code == 200, response.text
            assert calls and set(calls) == {expected}


# --- configuration ---------------------------------------------------------


def test_rules_survive_the_hand_off_to_worker_processes(monkeypatch):
    config = ProxyConfig(savings_profile="balanced", savings_profile_rules=_rules(*RULES))
    payload = json.dumps(server._proxy_config_payload(config))
    monkeypatch.setenv(server._MULTI_WORKER_CONFIG_ENV, payload)
    assert server._proxy_config_from_env().savings_profile_rules == config.savings_profile_rules


@pytest.mark.parametrize(("operator_value", "expected"), [(None, False), ("1", True)])
def test_factory_start_keeps_only_operator_settings_across_profiles(
    monkeypatch, operator_value, expected
):
    """``create_app_from_env`` seeds coding's env before it reads the config."""
    import os

    # monkeypatch restores the env the factory seeds.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for key in [key for key in os.environ if key.startswith("HEADROOM_")]:
        if key not in {"HEADROOM_WORKSPACE_DIR", "HEADROOM_CONFIG_DIR"}:
            del os.environ[key]
    os.environ["HEADROOM_SAVINGS_PROFILE_RULES"] = json.dumps(
        [{"profile": "balanced", "headers": {"x-team": "a"}}]
    )
    if operator_value is not None:
        os.environ["HEADROOM_COMPRESS_USER_MESSAGES"] = operator_value

    proxy = server.create_app_from_env().state.proxy
    assert proxy_pipeline_kwargs(proxy.config)["compress_user_messages"] is True
    with use_request_savings_profile(proxy.savings_profile_selector._profiles["balanced"]):
        assert proxy_pipeline_kwargs(proxy.config)["compress_user_messages"] is expected
        assert not find_content_router(proxy.openai_pipeline)._cross_turn_dedup_enabled
