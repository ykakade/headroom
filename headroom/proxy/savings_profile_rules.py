"""Pick a savings profile per request, from the caller's API key or headers.

One proxy can serve clients with different compression needs. The operator
declares an ordered list of rules in ``HEADROOM_SAVINGS_PROFILE_RULES``; the
first rule whose conditions all match names the profile for that request, and a
request that matches no rule keeps the proxy's own ``HEADROOM_SAVINGS_PROFILE``.

Parsing and matching are pure. :class:`SavingsProfileMiddleware` binds the
chosen profile to the request context, where ``headroom.agent_savings`` and
``HeadroomProxy``'s pipelines read it.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl

from headroom.agent_savings import (
    RequestSavingsProfile,
    known_savings_profiles,
    use_request_savings_profile,
)

logger = logging.getLogger(__name__)

SAVINGS_PROFILE_RULES_ENV = "HEADROOM_SAVINGS_PROFILE_RULES"

_API_KEY_HEADERS = ("x-api-key", "api-key", "x-goog-api-key")
# A pattern on one of these would put a credential in the config, so a rule has
# to use ``api_key_sha256`` instead.
_CREDENTIAL_HEADERS = frozenset(
    {*_API_KEY_HEADERS, "authorization", "proxy-authorization", "cookie", "x-headroom-proxy-token"}
)
_ALLOWED_RULE_KEYS = frozenset({"profile", "headers", "api_key_sha256", "name"})
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class SavingsProfileRule:
    """One ordered rule. Every condition that is set must match (logical AND)."""

    profile: str
    """Savings profile to use when this rule matches."""

    headers: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Lowercase header name -> shell-style patterns; any one pattern may match."""

    api_key_sha256: tuple[str, ...] = ()
    """SHA-256 hex digests of the API keys this rule applies to."""

    name: str = ""
    """Label shown in logs and ``/stats``."""

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SavingsProfileRule:
        """Rebuild an already validated rule from a serialized ``ProxyConfig``."""
        return cls(
            profile=payload["profile"],
            headers={name: tuple(patterns) for name, patterns in payload["headers"].items()},
            api_key_sha256=tuple(payload["api_key_sha256"]),
            name=payload["name"],
        )

    def matches(self, headers: Mapping[str, list[str]], api_key_digests: Iterable[str]) -> bool:
        """True when every set condition holds for this request."""
        if self.api_key_sha256 and not set(self.api_key_sha256).intersection(api_key_digests):
            return False
        return all(
            any(
                fnmatch.fnmatchcase(value.lower(), pattern.lower())
                for value in headers.get(name, ())
                for pattern in patterns
            )
            for name, patterns in self.headers.items()
        )


def parse_savings_profile_rules(raw: str | None) -> tuple[SavingsProfileRule, ...]:
    """Parse the ``HEADROOM_SAVINGS_PROFILE_RULES`` JSON array.

    Bad config never stops the proxy: a malformed rule is skipped with a
    warning instead of being widened, and the other rules still apply.
    """
    if not raw or not raw.strip():
        return ()
    try:
        entries = json.loads(raw)
    except ValueError as exc:
        logger.warning("invalid %s JSON; ignoring: %s", SAVINGS_PROFILE_RULES_ENV, exc)
        return ()
    if not isinstance(entries, list):
        logger.warning("%s must be a JSON array; ignoring", SAVINGS_PROFILE_RULES_ENV)
        return ()
    rules = []
    for number, entry in enumerate(entries, start=1):
        try:
            rules.append(_rule_from_entry(entry, number))
        except ValueError as exc:
            logger.warning("savings profile rule #%d %s; skipping", number, exc)
    return tuple(rules)


def _rule_from_entry(entry: object, number: int) -> SavingsProfileRule:
    """Validate one rule object. Errors never repeat a configured value."""
    if not isinstance(entry, dict):
        raise ValueError("is not an object")
    unknown = sorted(set(entry) - _ALLOWED_RULE_KEYS)
    if unknown:
        # An ignored typo would silently widen the rule.
        raise ValueError(f"has unknown key(s) {unknown}")

    profile = entry.get("profile")
    profile = profile.strip().lower() if isinstance(profile, str) else None
    if profile not in known_savings_profiles():
        raise ValueError(f"needs a 'profile' from {list(known_savings_profiles())}")

    raw_headers = entry.get("headers", {})
    if not isinstance(raw_headers, dict):
        raise ValueError("has a 'headers' value that is not an object")
    headers: dict[str, tuple[str, ...]] = {}
    for raw_name, raw_patterns in raw_headers.items():
        header = raw_name.strip().lower()
        if header in _CREDENTIAL_HEADERS:
            raise ValueError(f"matches credential header {header!r}; use 'api_key_sha256'")
        headers[header] = _string_list(raw_patterns, f"headers[{header!r}]")

    digests: tuple[str, ...] = ()
    if "api_key_sha256" in entry:
        digests = tuple(
            digest.lower() for digest in _string_list(entry["api_key_sha256"], "api_key_sha256")
        )
        if not all(_SHA256_HEX.fullmatch(digest) for digest in digests):
            raise ValueError("has an 'api_key_sha256' that is not a SHA-256 hex digest")

    if not headers and not digests:
        raise ValueError(
            "has no condition; set HEADROOM_SAVINGS_PROFILE to change the default profile"
        )
    name = entry.get("name") or f"rule-{number}"
    if not isinstance(name, str):
        raise ValueError("has a 'name' that is not a string")
    return SavingsProfileRule(profile=profile, headers=headers, api_key_sha256=digests, name=name)


def _string_list(value: object, label: str) -> tuple[str, ...]:
    values = [value] if isinstance(value, str) else value
    if (
        not isinstance(values, list)
        or not values
        or not all(isinstance(item, str) and item for item in values)
    ):
        raise ValueError(f"needs a non-empty string or list of strings for {label}")
    return tuple(values)


def _request_api_keys(headers: Mapping[str, list[str]], query_string: bytes) -> list[str]:
    """Every provider key the request carries, wherever its API puts it."""
    keys = [value.strip() for name in _API_KEY_HEADERS for value in headers.get(name, ())]
    for value in headers.get("authorization", ()):
        scheme, _, token = value.partition(" ")
        if scheme.lower() == "bearer":
            keys.append(token.strip())
    # Gemini clients may send the key as ``?key=``.
    keys.extend(value for name, value in parse_qsl(query_string.decode("latin-1")) if name == "key")
    return [key for key in keys if key]


class SavingsProfileSelector:
    """Applies the rules to requests and counts what each one matched."""

    def __init__(
        self,
        rules: tuple[SavingsProfileRule, ...],
        profiles: Mapping[str, RequestSavingsProfile],
    ) -> None:
        self._rules = rules
        self._profiles = profiles
        self._match_counts = [0] * len(rules)
        self._uses_api_keys = any(rule.api_key_sha256 for rule in rules)

    def select(self, scope: Mapping[str, Any]) -> RequestSavingsProfile | None:
        """Profile for an ASGI scope; ``None`` keeps the proxy's own profile.

        ``None`` also covers a rule that names the profile the proxy already
        runs, which lets a rule exempt a client from the rules after it.
        """
        headers: dict[str, list[str]] = {}
        for raw_name, raw_value in scope.get("headers", ()):
            headers.setdefault(raw_name.decode("latin-1").lower(), []).append(
                raw_value.decode("latin-1")
            )
        digests: list[str] = []
        if self._uses_api_keys:
            digests = [
                hashlib.sha256(key.encode("latin-1", "replace")).hexdigest()
                for key in _request_api_keys(headers, scope.get("query_string", b""))
            ]
        for index, rule in enumerate(self._rules):
            if rule.matches(headers, digests):
                self._match_counts[index] += 1
                logger.debug("savings profile %r selected by rule %r", rule.profile, rule.name)
                return self._profiles.get(rule.profile)
        return None

    def snapshot(self) -> list[dict[str, Any]]:
        """Rules and match counts for ``/stats``; no patterns or key digests."""
        return [
            {"name": rule.name, "profile": rule.profile, "matched_requests": count}
            for rule, count in zip(self._rules, self._match_counts)
        ]


class SavingsProfileMiddleware:
    """Binds the selected profile to each model request.

    Raw ASGI, so HTTP and WebSocket requests follow one rule. Model traffic is
    ``POST`` or WebSocket; other methods keep the proxy's profile, so a health
    check or dashboard poll always reports the proxy's own settings.
    """

    def __init__(self, app: Any, *, selector: SavingsProfileSelector) -> None:
        self.app = app
        self.selector = selector

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        profile = None
        if scope["type"] == "websocket" or (scope["type"] == "http" and scope["method"] == "POST"):
            profile = self.selector.select(scope)
        with use_request_savings_profile(profile):
            await self.app(scope, receive, send)
