from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from scripts.update_news import (
    add_source_tier_fields,
    independent_source_stats,
    merge_story_items,
    origin_key_for_item,
    parse_google_news_feed,
    story_passes_brief_gate,
)

NOW = datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc)
TITLE = "OpenAI releases a new reasoning model for coding agents"


def make_item(idx: int, *, site_id: str, source: str, hours_ago: float = 1, title: str = TITLE) -> dict:
    item = {
        "id": f"item-{idx}",
        "site_id": site_id,
        "site_name": site_id.title(),
        "source": source,
        "title": title,
        "url": f"https://example{idx}.com/story",
        "published_at": (NOW - timedelta(hours=hours_ago)).isoformat().replace("+00:00", "Z"),
        "ai_is_related": True,
        "ai_score": 0.9,
    }
    return add_source_tier_fields(item)


@pytest.fixture(autouse=True)
def default_thresholds(monkeypatch):
    monkeypatch.delenv("RISING_MIN_SOURCES", raising=False)
    monkeypatch.delenv("RISING_WINDOW_HOURS", raising=False)


@pytest.mark.parametrize(
    ("site_id", "source", "expected"),
    [
        ("hackernews", "HN Algolia · AI 24h", "hackernews"),
        ("zeli", "Hacker News · 24h最热", "hackernews"),
        ("newsnow", "hackernews", "hackernews"),
        ("techurls", "Hacker News", "hackernews"),
        ("newsnow", "producthunt", "producthunt"),
        ("techurls", "Techmeme", "outlet:techmeme"),
        ("curated_media", "TechCrunch AI", "outlet:techcrunch"),
        ("socialdata_x", "@someone", "x"),
        ("googlenews", "Google News · Reuters", "googlenews"),
        ("buzzing", "www.example.com", "hackernews"),
        ("aibase", "AIbase", "aibase"),
    ],
)
def test_origin_key_collapses_mirrors(site_id, source, expected):
    assert origin_key_for_item({"site_id": site_id, "source": source}) == expected


def test_three_hn_mirrors_are_one_independent_source():
    items = [
        make_item(1, site_id="hackernews", source="HN Algolia · AI 24h"),
        make_item(2, site_id="zeli", source="Hacker News · 24h最热"),
        make_item(3, site_id="techurls", source="Hacker News"),
    ]
    stats = independent_source_stats(items)
    assert stats["count"] == 1
    assert stats["origins"] == ["hackernews"]


def test_independent_sources_must_fall_inside_window():
    items = [
        make_item(1, site_id="hackernews", source="HN", hours_ago=30),
        make_item(2, site_id="aibase", source="AIbase", hours_ago=2),
        make_item(3, site_id="googlenews", source="Google News · Reuters", hours_ago=1),
    ]
    assert independent_source_stats(items, window_hours=12)["count"] == 2
    assert independent_source_stats(items, window_hours=48)["count"] == 3


def test_story_is_rising_only_with_three_independent_sources_in_window():
    mirrored = [
        make_item(1, site_id="hackernews", source="HN Algolia · AI 24h"),
        make_item(2, site_id="zeli", source="Hacker News · 24h最热"),
        make_item(3, site_id="newsnow", source="hackernews"),
    ]
    for item in mirrored:
        item["url"] = "https://example.com/same"
    stories, _ = merge_story_items(mirrored, NOW, 24)
    assert len(stories) == 1
    assert stories[0]["duplicate_count"] == 3
    assert stories[0]["independent_source_count"] == 1
    assert stories[0]["rising"] is False
    assert stories[0]["category"] != "multi_source"

    independent = [
        make_item(1, site_id="hackernews", source="HN Algolia · AI 24h"),
        make_item(2, site_id="aibase", source="AIbase", hours_ago=2),
        make_item(3, site_id="googlenews", source="Google News · Reuters", hours_ago=3),
    ]
    for item in independent:
        item["url"] = "https://example.com/same"
    stories, _ = merge_story_items(independent, NOW, 24)
    assert stories[0]["independent_source_count"] == 3
    assert stories[0]["rising"] is True
    assert stories[0]["category"] == "multi_source"


def test_rising_threshold_is_configurable(monkeypatch):
    monkeypatch.setenv("RISING_MIN_SOURCES", "2")
    items = [
        make_item(1, site_id="hackernews", source="HN"),
        make_item(2, site_id="aibase", source="AIbase"),
    ]
    for item in items:
        item["url"] = "https://example.com/same"
    stories, _ = merge_story_items(items, NOW, 24)
    assert stories[0]["rising"] is True


def test_brief_gate_prefers_independent_count():
    assert story_passes_brief_gate({"source_count": 3, "independent_source_count": 1, "score": 0.1}) is False
    assert story_passes_brief_gate({"source_count": 2, "score": 0.1}) is True


GOOGLE_NEWS_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>"OpenAI" - Google News</title>
<item>
  <title>OpenAI ships a new model - Reuters</title>
  <link>https://news.google.com/rss/articles/CBMiAAA?oc=5</link>
  <pubDate>Tue, 02 Jun 2026 10:00:00 GMT</pubDate>
  <source url="https://www.reuters.com">Reuters</source>
</item>
<item>
  <title>Old story - The Verge</title>
  <link>https://news.google.com/rss/articles/CBMiBBB?oc=5</link>
  <pubDate>Fri, 01 May 2026 10:00:00 GMT</pubDate>
  <source url="https://www.theverge.com">The Verge</source>
</item>
</channel></rss>"""


def test_parse_google_news_feed_strips_publisher_and_old_items():
    items = parse_google_news_feed(GOOGLE_NEWS_RSS, "OpenAI", NOW)
    assert len(items) == 1
    item = items[0]
    assert item.site_id == "googlenews"
    assert item.title == "OpenAI ships a new model"
    assert item.source == "Google News · Reuters"
    assert item.meta["publisher"] == "Reuters"
    assert item.meta["google_news_query"] == "OpenAI"
