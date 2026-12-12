"""Build numbered source excerpts without changing original line coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import unquote

from synthesis.markdown_sections import _headings_outside_fences, _slug

_LINK = re.compile(r"\]\(#([^()\s]+)\)")


def numbered(text):
    return "\n".join(f"{index}: {line}" for index, line in enumerate(text.splitlines(), 1))


@dataclass(frozen=True)
class SourceContext:
    text: str
    ranges: tuple[tuple[int, int], ...]


def _merge(ranges):
    result = []
    for start, end in sorted(ranges):
        if result and start <= result[-1][1] + 1:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return tuple(result)


def source_context(text, primary, settings, *, evidence=()):
    """Always show the primary excerpt and explicitly reviewed evidence.

    Add directly linked sections and parent headings/bodies when they fit the
    source character budget. References supply context, not additional focuses.
    """
    lines = text.splitlines()
    if settings.source_context == "full":
        return SourceContext(numbered(text), ((1, len(lines)),))

    start, end = primary["line_start"], primary["line_end"]
    selected = _merge([(start, end), *((span.line_start, span.line_end) for span in evidence)])

    def render(ranges):
        return "\n\n".join(
            "\n".join(f"{i}: {lines[i - 1]}" for i in range(first, last + 1))
            for first, last in ranges
        )

    by_anchor = {}
    ancestors = []
    headings = _headings_outside_fences(text)
    for index, (line, level, title, anchor) in enumerate(headings):
        boundary = headings[index + 1][0] if index + 1 < len(headings) else len(lines)
        direct = (line + 1, boundary)
        for key in filter(None, (anchor, _slug(title))):
            by_anchor.setdefault(key, direct)
        if line + 1 <= start:
            while ancestors and ancestors[-1][0] >= level:
                ancestors.pop()
            if line + 1 < start:
                ancestors.append((level, direct))

    rendered = render(selected)
    references = [by_anchor[unquote(anchor)] for anchor in _LINK.findall("\n".join(lines[start - 1:end]))
                  if unquote(anchor) in by_anchor]
    for nearby in [*references, *(span for _, span in reversed(ancestors))]:
        added = _merge([*selected, nearby])
        candidate = render(added)
        if len(candidate) <= settings.max_source_chars:
            selected, rendered = added, candidate
    return SourceContext(rendered, selected)
