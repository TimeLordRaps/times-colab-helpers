"""Real local HTTP protocol checks; no hosted model or GPU is invoked."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from times_colab_helpers.clients import ChatClient, FunctionClient, ModelClientError


@pytest.fixture
def endpoint():
    state = {
        "requests": [],
        "statuses": [],
        "finish": "stop",
        "content": "complete text",
        "redirect": None,
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append({"body": body, "authorization": self.headers.get("Authorization")})
            code = state["statuses"].pop(0) if state["statuses"] else 200
            self.send_response(code)
            if state["redirect"]:
                self.send_header("Location", state["redirect"])
            self.end_headers()
            payload = {
                "choices": [
                    {
                        "finish_reason": state["finish"],
                        "message": {"content": state["content"]},
                    }
                ]
            }
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions", state
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def make_client(url, **kwargs):
    return ChatClient(url, "fixture-model", "fixture-revision", retry_delay=0, **kwargs)


def test_real_http_explicit_credentials_and_no_hidden_output_cap(endpoint, monkeypatch):
    url, state = endpoint
    client = make_client(url, api_key_env="FIXTURE_API_KEY", generation={"temperature": 0})
    assert not state["requests"]
    monkeypatch.setenv("FIXTURE_API_KEY", "private-fixture-credential")
    assert client.complete([{"role": "user", "content": "test"}]) == "complete text"
    request = state["requests"][0]
    assert request["authorization"] == "Bearer private-fixture-credential"
    assert request["body"]["model"] == "fixture-model"
    assert "max_tokens" not in request["body"]
    assert "private-fixture-credential" not in repr(client)
    assert "127.0.0.1" not in repr(client)


def test_retryable_http_is_bounded(endpoint):
    url, state = endpoint
    state["statuses"] = [429, 503, 200]
    assert make_client(url).complete([{"role": "user", "content": "test"}]) == "complete text"
    assert len(state["requests"]) == 3
    state["statuses"] = [503, 503, 503, 200]
    with pytest.raises(ModelClientError, match="HTTP 503"):
        make_client(url, max_attempts=2).complete([{"role": "user", "content": "test"}])
    assert len(state["requests"]) == 5


def test_authentication_error_is_not_retried(endpoint):
    url, state = endpoint
    state["statuses"] = [401, 200]
    with pytest.raises(ModelClientError, match="HTTP 401"):
        make_client(url).complete([{"role": "user", "content": "test"}])
    assert len(state["requests"]) == 1


def test_redirect_does_not_forward_credential(endpoint, monkeypatch):
    url, state = endpoint
    monkeypatch.setenv("FIXTURE_API_KEY", "private-fixture-credential")
    state["statuses"] = [307]
    state["redirect"] = url + "/redirected"
    with pytest.raises(ModelClientError, match="HTTP 307"):
        make_client(url, api_key_env="FIXTURE_API_KEY").complete([{"role": "user", "content": "test"}])
    assert len(state["requests"]) == 1


@pytest.mark.parametrize("finish", ["length", "content_filter", "tool_calls", None])
def test_incomplete_response_is_not_returned_as_success(endpoint, finish):
    url, state = endpoint
    state["finish"] = finish
    with pytest.raises(ModelClientError, match="did not finish normally"):
        make_client(url).complete([{"role": "user", "content": "test"}])
    assert len(state["requests"]) == 1


def test_generation_config_is_snapshotted_and_identity_changes(endpoint):
    url, state = endpoint
    generation = {"temperature": 0, "max_tokens": 25000}
    client = make_client(url, generation=generation)
    identity = client.identity
    generation["temperature"] = 1
    assert client.identity == identity
    client.complete([{"role": "user", "content": "test"}])
    assert state["requests"][0]["body"]["temperature"] == 0
    assert state["requests"][0]["body"]["max_tokens"] == 25000
    assert make_client(url, generation=generation).identity != identity
    assert ChatClient(url, "fixture-model", "different-revision").identity != client.identity


@pytest.mark.parametrize(
    "url",
    [
        "https://user:password@example.invalid/v1",
        "https://example.invalid/?api_key=x",
        "file:///tmp/test",
    ],
    ids=["embedded-credentials", "credential-query", "non-http"],
)
def test_credential_url_and_non_http_rejected(url):
    with pytest.raises(ValueError, match="Endpoint"):
        make_client(url)


def test_generation_cannot_override_protocol_or_contain_secrets():
    with pytest.raises(ValueError, match="protocol"):
        make_client("https://example.invalid/v1", generation={"messages": []})
    with pytest.raises(ValueError, match="credentials"):
        make_client("https://example.invalid/v1", generation={"api_key": "fixture"})


def test_function_adapter_requires_identity_and_hides_exception_values():
    def failing(messages):
        raise ValueError("private-dataset-text must not enter diagnostics")

    client = FunctionClient(failing, "fixture-version")
    with pytest.raises(ModelClientError) as exc:
        client.complete([{"role": "user", "content": "test"}])
    assert "private-dataset-text" not in str(exc.value)
    assert FunctionClient(lambda _: "x", "fixture-version").identity == client.identity
    assert FunctionClient(lambda _: "x", "new-version").identity != client.identity


def test_missing_env_credential_fails_before_request(endpoint, monkeypatch):
    url, state = endpoint
    monkeypatch.delenv("FIXTURE_API_KEY", raising=False)
    with pytest.raises(ModelClientError, match="environment variable is empty"):
        make_client(url, api_key_env="FIXTURE_API_KEY").complete([{"role": "user", "content": "test"}])
    assert not state["requests"]


def test_bounded_response_size(endpoint):
    url, state = endpoint
    state["content"] = "x" * 200
    with pytest.raises(ModelClientError, match="response-size"):
        make_client(url, max_response_bytes=64).complete([{"role": "user", "content": "test"}])
