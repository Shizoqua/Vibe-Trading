"""Regression: emphasis passes must not rewrite a Markdown link's URL.

Links are converted to ``<a href>`` before bold/italic/strikethrough run, so
an ``_``, ``__`` or ``~~`` pair inside the URL was turned into ``<b>``/``<i>``/
``<s>`` tags inside the ``href`` attribute, breaking the link target.
"""

from __future__ import annotations

import pytest

from src.channels.telegram import _markdown_to_telegram_html


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/x/y/blob/main/__init__.py",
        "http://example.com/_private_",
        "http://example.com/a__b__c",
        "http://example.com/a~~b~~c",
    ],
)
def test_link_url_with_emphasis_markers_is_preserved(url: str) -> None:
    html = _markdown_to_telegram_html(f"[src]({url})")

    assert html == f'<a href="{url}">src</a>'


def test_emphasis_inside_link_text_still_renders() -> None:
    html = _markdown_to_telegram_html("[**bold** link](https://a.com/x)")

    assert html == '<a href="https://a.com/x"><b>bold</b> link</a>'
