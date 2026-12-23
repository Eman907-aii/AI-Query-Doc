from __future__ import annotations

import httpx

from ui import api_client

_HTTPX_CLIENT = httpx.Client


def _client_factory(handler):
    transport = httpx.MockTransport(handler)

    def factory(**kwargs):
        return _HTTPX_CLIENT(transport=transport, **kwargs)

    return factory


def test_api_client_sends_streamlit_backend_bearer_token(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"documents": [], "total": 0})

    monkeypatch.setattr(api_client.httpx, "Client", _client_factory(handler))
    monkeypatch.setenv("API_AUTH_TOKEN", "test-token-with-at-least-32-characters")

    result = api_client._request_json("GET", "/documents", base_url="https://api.example.test")

    assert result.ok
    assert requests[0].headers["authorization"] == (
        "Bearer test-token-with-at-least-32-characters"
    )


def test_api_client_never_sends_bearer_token_over_public_http(monkeypatch):
    monkeypatch.setenv("API_AUTH_TOKEN", "test-token-with-at-least-32-characters")

    result = api_client._request_json("GET", "/documents", base_url="http://api.example.test")

    assert not result.ok
    assert result.error == "API_AUTH_TOKEN can only be sent to HTTPS endpoints."
