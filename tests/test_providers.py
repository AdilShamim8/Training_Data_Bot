"""Contract tests for model providers against a local mock endpoint."""
import http.server
import json
import threading

import pytest

from training_data_bot.core.exceptions import ConfigurationError
from training_data_bot.core.resilience import RetryPolicy, UsageBudget
from training_data_bot.generation.providers import (
    BudgetRefusedError,
    GenerationRequest,
    HFInferenceProvider,
    NullProvider,
    OpenAICompatibleProvider,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderResponseError,
)

REPLY = {
    "choices": [{"message": {"content": "mock completion"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
}


class MockHandler(http.server.BaseHTTPRequestHandler):
    state = {"requests": 0, "rate_limited_once": False}

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockHandler.state["requests"] += 1
        MockHandler.state["last_body"] = body
        MockHandler.state["last_auth"] = self.headers.get("Authorization", "")

        if body.get("model") == "unauthorized-model":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b"{}")
            return
        if not MockHandler.state["rate_limited_once"]:
            MockHandler.state["rate_limited_once"] = True
            self.send_response(429)
            self.end_headers()
            self.wfile.write(b"{}")
            return
        if body.get("model") == "malformed":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"unexpected": true}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(REPLY).encode())


@pytest.fixture
def server():
    MockHandler.state = {"requests": 0, "rate_limited_once": False}
    httpd = http.server.HTTPServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()


def _provider(server, model="test-model", budget=None, **kwargs):
    return OpenAICompatibleProvider(
        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
        api_key="test-key-123",
        model=model,
        budget=budget or UsageBudget(),
        retry_policy=RetryPolicy(max_attempts=3, backoff_seconds=0.0, retry_on=(ProviderRateLimitError, ProviderResponseError)),
        **kwargs,
    )


def test_configuration_requires_base_key_and_model(monkeypatch):
    for removal in ("TRAINING_DATA_BOT_API_BASE", "OPENAI_BASE_URL", "TRAINING_DATA_BOT_API_KEY", "OPENAI_API_KEY", "TRAINING_DATA_BOT_MODEL"):
        monkeypatch.delenv(removal, raising=False)
    with pytest.raises(ConfigurationError) as excinfo:
        OpenAICompatibleProvider()
    assert "API base URL" in str(excinfo.value)


def test_no_default_model_is_a_deliberate_choice(monkeypatch):
    monkeypatch.setenv("TRAINING_DATA_BOT_API_BASE", "http://localhost:9")
    monkeypatch.setenv("TRAINING_DATA_BOT_API_KEY", "k")
    monkeypatch.delenv("TRAINING_DATA_BOT_MODEL", raising=False)
    with pytest.raises(ConfigurationError) as excinfo:
        OpenAICompatibleProvider()
    assert "no default model" in str(excinfo.value)


def test_completion_happy_path_contract(server):
    provider = _provider(server)
    response = provider.complete(GenerationRequest(system="be brief", prompt="hello"))
    assert response.text == "mock completion"
    assert response.provider_id == "openai-compatible"
    assert response.model_id == "test-model"
    assert response.usage["completion_tokens"] == 5
    # request shape on the wire
    body = MockHandler.state["last_body"]
    assert body["model"] == "test-model"
    assert body["messages"][0] == {"role": "system", "content": "be brief"}
    assert body["messages"][1] == {"role": "user", "content": "hello"}
    assert MockHandler.state["last_auth"] == "Bearer test-key-123"
    assert "test-key-123" not in repr(response)  # credentials never ride along


def test_rate_limit_is_retried_then_succeeds(server):
    MockHandler.state["rate_limited_once"] = False
    provider = _provider(server)
    response = provider.complete(GenerationRequest(prompt="x"))
    assert response.text == "mock completion"
    assert MockHandler.state["requests"] == 2  # 429 then success


def test_auth_failure_is_fatal_not_retried(server):
    MockHandler.state["rate_limited_once"] = True
    provider = _provider(server, model="unauthorized-model")
    requests_before = MockHandler.state["requests"]
    with pytest.raises(ProviderAuthError):
        provider.complete(GenerationRequest(prompt="x"))
    assert MockHandler.state["requests"] == requests_before + 1


def test_malformed_response_raises_typed_error(server):
    MockHandler.state["rate_limited_once"] = True
    provider = _provider(server, model="malformed")
    with pytest.raises(ProviderResponseError):
        provider.complete(GenerationRequest(prompt="x"))


def test_budget_refusal_happens_before_the_call(server):
    MockHandler.state["rate_limited_once"] = True
    provider = _provider(server, budget=UsageBudget(max_calls=0))
    requests_before = MockHandler.state["requests"]
    with pytest.raises(BudgetRefusedError):
        provider.complete(GenerationRequest(prompt="x"))
    assert MockHandler.state["requests"] == requests_before  # nothing sent


def test_hf_provider_uses_hf_token(monkeypatch, server):
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_token_xyz")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    provider = HFInferenceProvider(
        base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
        model="hf-model",
    )
    MockHandler.state["rate_limited_once"] = True
    response = provider.complete(GenerationRequest(prompt="x"))
    assert response.provider_id == "hf-inference"
    assert MockHandler.state["last_auth"] == "Bearer hf_token_xyz"


def test_null_provider_refuses_loudly():
    with pytest.raises(ConfigurationError):
        NullProvider().complete(GenerationRequest(prompt="x"))
