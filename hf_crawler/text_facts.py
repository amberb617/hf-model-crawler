"""Decisions over text: chat templates, network indicators, names. No I/O."""

import re
from datetime import datetime

SUSPICIOUS_TEMPLATE_PATTERNS = [
    r"\.\s*__\w+__",                          # attribute access to a dunder: x.__class__
    r"\[\s*['\"]__\w+__['\"]\s*\]",            # the same through an index: x['__globals__']
    r"\|\s*attr\s*\(",                        # the attr filter, used to dodge dunder filters
    r"\b(?:os|subprocess|sys)\.\w+\(",
    r"(?:\.(?:popen|system)|\b(?:eval|exec|getattr|__import__))\(",
    r"\b(?:cycler|joiner|lipsum)\b",         # Jinja globals used to reach Python internals
]
_SUSPICIOUS = [re.compile(pattern) for pattern in SUSPICIOUS_TEMPLATE_PATTERNS]
_HOST = re.compile(r"(?<![\w.-])((?:[a-z0-9-]+\.)+[a-z]{2,}|(?:\d{1,3}\.){3}\d{1,3})(?![\w-])", re.I)
_WHITESPACE = re.compile(r"\s+")


def count_suspicious_template_constructs(template):
    return sum(len(pattern.findall(template)) for pattern in _SUSPICIOUS)


def count_indicator_matches(text, indicators):
    """How many distinct hosts or IPs in `text` are on the indicator list."""
    hosts = {match.lower() for match in _HOST.findall(text)}
    return sum(1 for host in hosts if _host_matches(host, indicators))


def _host_matches(host, indicators):
    return any(host == bad or host.endswith("." + bad) for bad in indicators)


def clean_card_text(text, max_chars):
    return _WHITESPACE.sub(" ", text).strip()[:max_chars]


def edit_distance(a, b, limit):
    """Levenshtein distance, or `limit` when it is at least `limit`."""
    if abs(len(a) - len(b)) >= limit:
        return limit
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (char_a != char_b)))
        if min(current) >= limit:
            return limit
        previous = current
    return min(previous[-1], limit)


def nearest_more_popular_name_distance(name, publisher, downloads, others, limit):
    """Smallest edit distance to a more-downloaded repo name from another publisher.

    `others` is a list of (name, publisher, downloads). Returns None when there
    is nothing more popular to compare against.
    """
    best = None
    for other_name, other_publisher, other_downloads in others:
        if other_publisher == publisher or other_downloads <= downloads:
            continue
        distance = edit_distance(name, other_name, limit if best is None else best)
        if best is None or distance < best:
            best = distance
        if best == 0:
            break
    return best


def is_recent(created_at, now, max_age_days):
    """True when an ISO timestamp is at most `max_age_days` before `now`."""
    try:
        created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return False
    return (now - created).days <= max_age_days
