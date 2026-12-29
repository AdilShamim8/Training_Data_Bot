"""Hardened web fetching (sync engine).

Threat model: untrusted URLs reaching an internal network. The fetcher
implements the standard SSRF defenses before any connection is made:

- scheme allowlist (http/https only)
- port allowlist (80/443 by default)
- DNS resolution with private/reserved/loopback/link-local address blocking
- redirect re-validation: every hop is re-checked against the same guards
  (an attacker-controlled redirect cannot bounce the request to an internal
  service)
- response size cap and read timeouts
- content-type allowlist for text-bearing responses

``allow_private=True`` deliberately widens the guard for local/test use and is
recorded in the resulting document metadata so the relaxation is auditable.
"""
from __future__ import annotations

import ipaddress
import socket
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

from .base import RawDocument, SourceReader
from .html_reader import HTMLReader
from ...core.exceptions import DocumentLoadError
from ...core.resilience import RetryPolicy

ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_PORTS: Set[int] = {80, 443}
ALLOWED_CONTENT_TYPES = (
    "text/html",
    "text/plain",
    "text/markdown",
    "application/json",
    "application/xml",
    "text/xml",
)


class FetchBlockedError(DocumentLoadError):
    """A fetch was refused by the SSRF/content policy (never retried)."""


def resolve_host(hostname: str) -> List[str]:
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as error:
        raise FetchBlockedError(f"cannot resolve host: {hostname}") from error
    return sorted({info[4][0] for info in infos})


def check_address_allowed(address: str, allow_private: bool) -> None:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError as error:
        raise FetchBlockedError(f"invalid resolved address for host: {address}") from error
    blocked = (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )
    if blocked and not allow_private:
        raise FetchBlockedError(
            f"host resolves to a private/reserved address ({address}); "
            "internal targets are blocked by the SSRF guard"
        )


def validate_url(url: str, allowed_ports: Set[int], allow_private: bool) -> Dict[str, Any]:
    parsed = urlparse(url)
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise FetchBlockedError(f"scheme '{parsed.scheme}' is not allowed (http/https only)")
    if not parsed.hostname:
        raise FetchBlockedError("URL has no hostname")
    if parsed.port is not None and parsed.port not in allowed_ports:
        raise FetchBlockedError(
            f"port {parsed.port} is not in the allowed set {sorted(allowed_ports)}"
        )
    addresses = resolve_host(parsed.hostname)
    for address in addresses:
        check_address_allowed(address, allow_private)
    return {"hostname": parsed.hostname, "addresses": addresses}


class WebFetcher(SourceReader):
    format_name = "web"

    def __init__(
        self,
        timeout: float = 15.0,
        max_bytes: int = 2_000_000,
        max_redirects: int = 3,
        allowed_ports: Optional[Set[int]] = None,
        allow_private: bool = False,
        user_agent: str = "TrainingDataBot/0.2 (+research ingestion)",
        retry_policy: Optional["RetryPolicy"] = None,
    ):
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self.allowed_ports = set(allowed_ports or ALLOWED_PORTS)
        self.allow_private = allow_private
        self.user_agent = user_agent
        # transient transport failures are retried with backoff; policy
        # refusals (FetchBlockedError) and auth errors are never retried
        self.retry_policy = retry_policy or RetryPolicy(
            max_attempts=3,
            backoff_seconds=0.25,
            retry_on=(ConnectionError, TimeoutError),
        )
        self._html_reader = HTMLReader()

    def supports(self, source: str) -> bool:
        return source.startswith(("http://", "https://"))

    # ------------------------------------------------------------- fetching
    def fetch(self, url: str) -> Dict[str, Any]:
        from ...core.resilience import with_retry

        current_url = url
        hops = 0
        history: List[str] = []
        while True:
            url_info = validate_url(current_url, self.allowed_ports, self.allow_private)

            def _get(target: str):
                import httpx

                with httpx.Client(
                    timeout=self.timeout,
                    follow_redirects=False,
                    headers={"User-Agent": self.user_agent},
                ) as client:
                    return client.get(target)

            # SSRF refusals and auth failures raise before/inside this call
            # and are never retried; only transport errors retry.
            response = with_retry(lambda: _get(current_url), self.retry_policy)

            if response.is_redirect:
                hops += 1
                if hops > self.max_redirects:
                    raise FetchBlockedError(f"too many redirects (>{self.max_redirects})")
                location = response.headers.get("location", "")
                if not location:
                    raise FetchBlockedError("redirect without a Location header")
                from urllib.parse import urljoin

                next_url = urljoin(current_url, location)
                history.append(current_url)
                current_url = next_url
                continue

            response.raise_for_status()
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type and not any(content_type.startswith(t) for t in ALLOWED_CONTENT_TYPES):
                raise FetchBlockedError(
                    f"content-type '{content_type}' is not a supported text format"
                )

            body = response.content[: self.max_bytes + 1]
            truncated = len(body) > self.max_bytes
            if truncated:
                body = body[: self.max_bytes]

            return {
                "url": current_url,
                "final_url": current_url,
                "history": history,
                "content_type": content_type or "unknown",
                "truncated": truncated,
                "body": body,
                "resolved_addresses": url_info["addresses"],
            }

    # ------------------------------------------------------------- reader API
    def read(self, source: str, **options: Any) -> List[RawDocument]:
        result = self.fetch(source)
        body_text = result["body"].decode("utf-8", errors="replace")
        content_type = result["content_type"]

        title = ""
        if "html" in content_type or (not content_type and body_text.lstrip()[:1] == "<"):
            title, extracted, method = self._html_reader.extract(body_text)
        else:
            extracted = body_text
            method = "WebFetcher.raw"

        return [
            RawDocument(
                content=extracted,
                source_location=source,
                format="web",
                metadata={
                    "extraction_method": method,
                    "title": title,
                    "final_url": result["final_url"],
                    "redirect_history": result["history"],
                    "content_type": content_type,
                    "truncated": result["truncated"],
                    "resolved_addresses": result["resolved_addresses"],
                    "allow_private_override": self.allow_private,
                },
            )
        ]
