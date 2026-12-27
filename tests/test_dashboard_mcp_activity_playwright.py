"""Behavior-driven Playwright validation for the rolling MCP activity panel.

``/stats`` reports ``summary.mcp`` (built by ``_aggregate_mcp_events`` in
``headroom/proxy/cost.py``) but the dashboard never rendered it, so the Session
view looked idle for assistants that only call the MCP tools. These tests pin
when the panel shows, what it shows, and how it follows later polls.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from headroom.ccr.mcp_server import SESSION_WINDOW_SECONDS
from tests.test_dashboard_cache_net_playwright import _open_dashboard
from tests.test_dashboard_cache_ttl_playwright import _sample_stats

playwright = pytest.importorskip("playwright.sync_api")
Page = playwright.Page
expect = playwright.expect
sync_playwright = playwright.sync_playwright

_POLL = "() => Alpine.$data(document.body).pollDashboard(true)"


def _stats_with_mcp(mcp: Any) -> dict:
    stats = copy.deepcopy(_sample_stats())
    stats.setdefault("summary", {})["mcp"] = mcp
    return stats


def _counts(compressions: Any, tokens_removed: Any, retrievals: Any) -> dict[str, Any]:
    return {
        "compressions": compressions,
        "tokens_removed": tokens_removed,
        "retrievals": retrievals,
    }


def _expect_counts(page: Page, compressions: str, tokens_removed: str, retrievals: str) -> None:  # type: ignore[valid-type]
    expect(page.get_by_test_id("mcp-activity")).to_be_visible()
    expect(page.get_by_test_id("mcp-compressions")).to_have_text(compressions)
    expect(page.get_by_test_id("mcp-tokens-removed")).to_have_text(tokens_removed)
    expect(page.get_by_test_id("mcp-retrievals")).to_have_text(retrievals)


@pytest.fixture
def page() -> Iterator[Page]:  # type: ignore[valid-type]
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1600})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        yield page
        browser.close()
    assert errors == []


def test_panel_shows_all_three_counts_and_its_scope(page: Page) -> None:  # type: ignore[valid-type]
    _open_dashboard(page, _stats_with_mcp(_counts(12, 45_600, 3)))

    _expect_counts(page, "12", "45.6k", "3")
    panel = page.get_by_test_id("mcp-activity")
    expect(panel).to_contain_text(f"last {SESSION_WINDOW_SECONDS // 3600} hours")
    expect(panel).to_contain_text("sharing this workspace")
    expect(panel).to_contain_text("can span a proxy restart")

    artifact_dir = os.environ.get("HEADROOM_PLAYWRIGHT_ARTIFACT_DIR")
    if artifact_dir:
        Path(artifact_dir).mkdir(parents=True, exist_ok=True)
        panel.screenshot(path=str(Path(artifact_dir) / "dashboard-mcp-activity.png"))


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        (_counts(0, 0, 2), ("0", "0", "2")),
        (_counts(1, 0, 0), ("1", "0", "0")),
    ],
    ids=["retrieval-only", "compression-removed-nothing"],
)
def test_any_nonzero_count_keeps_the_zeros_visible(
    page: Page,  # type: ignore[valid-type]
    counts: dict[str, Any],
    expected: tuple[str, str, str],
) -> None:
    _open_dashboard(page, _stats_with_mcp(counts))

    _expect_counts(page, *expected)


@pytest.mark.parametrize(
    "mcp",
    [
        None,
        {},
        {"compressions": 1, "retrievals": 1},
        _counts(0, 0, 0),
        _counts("1", 60, 1),
        _counts(1, -60, 1),
        _counts(1, 60.5, 1),
    ],
    ids=["null", "empty", "partial", "all-zero", "string", "negative", "fractional"],
)
def test_unusable_counters_hide_only_the_panel(page: Page, mcp: Any) -> None:  # type: ignore[valid-type]
    _open_dashboard(page, _stats_with_mcp(mcp))

    expect(page.get_by_test_id("session-optimization")).to_be_visible()
    expect(page.get_by_test_id("token-usage")).to_be_visible()
    expect(page.get_by_test_id("mcp-activity")).to_have_count(0)


def test_stats_without_a_summary_hide_the_panel(page: Page) -> None:  # type: ignore[valid-type]
    stats = _sample_stats()
    stats.pop("summary", None)
    _open_dashboard(page, stats)

    expect(page.get_by_test_id("session-optimization")).to_be_visible()
    expect(page.get_by_test_id("mcp-activity")).to_have_count(0)


def test_later_polls_replace_the_counts_and_an_expired_window_hides_them(page: Page) -> None:  # type: ignore[valid-type]
    # The route handler serves this same dict, so edits land on the next poll.
    stats = _stats_with_mcp(_counts(5, 900, 4))
    _open_dashboard(page, stats)
    _expect_counts(page, "5", "900", "4")

    stats["summary"]["mcp"] = _counts(1, 60, 1)
    page.evaluate(_POLL)
    _expect_counts(page, "1", "60", "1")

    stats["summary"]["mcp"] = _counts(0, 0, 0)
    page.evaluate(_POLL)
    expect(page.get_by_test_id("mcp-activity")).to_have_count(0)


def test_failed_poll_uses_the_existing_offline_handling(page: Page) -> None:  # type: ignore[valid-type]
    _open_dashboard(page, _stats_with_mcp(_counts(1, 60, 1)))

    page.route("**/stats?*", lambda route: route.fulfill(status=503, body="{}"))
    page.evaluate(_POLL)

    assert page.evaluate("() => Alpine.$data(document.body).healthy") is False
    _expect_counts(page, "1", "60", "1")


def test_panel_belongs_to_the_session_view(page: Page) -> None:  # type: ignore[valid-type]
    _open_dashboard(page, _stats_with_mcp(_counts(1, 60, 1)))
    expect(page.get_by_test_id("mcp-activity")).to_be_visible()

    page.evaluate("() => { Alpine.$data(document.body).viewMode = 'history'; }")

    expect(page.get_by_test_id("mcp-activity")).to_have_count(0)


def test_panel_fits_a_narrow_screen(page: Page) -> None:  # type: ignore[valid-type]
    page.set_viewport_size({"width": 360, "height": 800})
    _open_dashboard(page, _stats_with_mcp(_counts(999_900, 999_900_000, 999_900)))

    panel = page.get_by_test_id("mcp-activity")
    expect(panel).to_be_visible()
    assert panel.evaluate("el => el.scrollWidth <= el.clientWidth")
    box = panel.bounding_box()
    assert box is not None
    assert box["x"] >= 0 and box["x"] + box["width"] <= 360
    # A label that wraps must not push its value off the shared row.
    values = panel.locator("dd").evaluate_all(
        "els => els.map(el => Math.round(el.getBoundingClientRect().top))"
    )
    assert len(values) == 3 and len(set(values)) == 1
