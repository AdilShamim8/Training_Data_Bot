"""SSRF and safety tests for the hardened web fetcher.

A local HTTP server on 127.0.0.1 exercises the guard exactly as an internal
target would in production: blocked by default, reachable only through an
explicit, auditable override.
"""
import http.server
import threading

import pytest

from training_data_bot.sources.readers import FetchBlockedError, WebFetcher

PAGE = b"""<html><head><title>Test Page</title></head>
<body><nav>nav chrome</nav><article>Served content body</article></body></html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/page.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
        elif self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/page.html")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/redirect-to-blocked-port":
            # port 1 is never in the allowed set; the guard fires before any
            # connection attempt, so nothing needs to listen there
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/page.html")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/octet":
            payload = b"\x00\x01binary"
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/big":
            payload = b"x" * 100_000
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()


def start_server():
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@pytest.fixture(scope="module")
def server():
    server = start_server()
    yield server
    server.shutdown()


@pytest.fixture(scope="module")
def base_url(server):
    return f"http://127.0.0.1:{server.server_address[1]}"


def _fetcher(server, **kwargs):
    return WebFetcher(
        allowed_ports={server.server_address[1]},
        allow_private=True,  # required to reach 127.0.0.1 in tests at all
        **kwargs,
    )


def test_loopback_is_blocked_by_default(base_url):
    fetcher = WebFetcher()  # no overrides: production posture
    with pytest.raises(FetchBlockedError) as excinfo:
        fetcher.fetch(f"{base_url}/page.html")
    # the request never reaches the server: refused on port or address policy
    message = str(excinfo.value)
    assert "not in the allowed set" in message or "SSRF guard" in message


def test_non_http_scheme_is_blocked():
    with pytest.raises(FetchBlockedError) as excinfo:
        WebFetcher().fetch("file:///etc/passwd")
    assert "scheme" in str(excinfo.value)


def test_successful_fetch_extracts_html(base_url, server):
    documents = _fetcher(server).read(f"{base_url}/page.html")
    assert len(documents) == 1
    assert "Served content body" in documents[0].content
    assert "nav chrome" not in documents[0].content
    assert documents[0].metadata["title"] == "Test Page"
    assert documents[0].metadata["allow_private_override"] is True


def test_redirects_are_followed_and_each_hop_revalidated(base_url, server):
    fetcher = _fetcher(server)
    result = fetcher.fetch(f"{base_url}/redirect")
    assert result["final_url"].endswith("/page.html")
    assert result["history"] == [f"{base_url}/redirect"]

    # hop re-validation: a redirect to a non-allowed port is refused mid-chain
    with pytest.raises(FetchBlockedError) as excinfo:
        fetcher.fetch(f"{base_url}/redirect-to-blocked-port")
    assert "not in the allowed set" in str(excinfo.value)


def test_unsupported_content_type_is_rejected(base_url, server):
    with pytest.raises(FetchBlockedError) as excinfo:
        _fetcher(server).fetch(f"{base_url}/octet")
    assert "content-type" in str(excinfo.value)


def test_response_size_cap_truncates_and_flags(base_url, server):
    fetcher = _fetcher(server, max_bytes=1_000)
    documents = fetcher.read(f"{base_url}/big")
    assert documents[0].metadata["truncated"] is True
    assert len(documents[0].content) <= 1_000
