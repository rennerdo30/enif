# MIT License - Enif RunPod Queue-Based Serverless handler.
#
# Proxies OpenAI-compatible serverless job payloads to the local `enif serve`
# instance started by `docker/entrypoint.sh`.

from __future__ import annotations

import os
from typing import Any, AsyncIterator

import httpx
import runpod

def _parse_port() -> int:
    raw = os.environ.get("ENIF_INTERNAL_PORT", "1234").strip()
    try:
        port = int(raw)
    except ValueError:
        return 1234
    return port if 1 <= port <= 65535 else 1234


INTERNAL_PORT = _parse_port()
BASE_URL = f"http://127.0.0.1:{INTERNAL_PORT}"
REQUEST_TIMEOUT = float(os.environ.get("ENIF_SERVERLESS_TIMEOUT", "600"))
_CLIENT: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _CLIENT
    if _CLIENT is None or _CLIENT.is_closed:
        _CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=10.0)
        )
    return _CLIENT

ALLOWED_ROUTES: dict[str, str] = {
    "/v1/chat/completions": "POST",
    "/v1/completions": "POST",
    "/v1/embeddings": "POST",
    "/v1/models": "GET",
    "/v1/rerank": "POST",
    "/v1/responses": "POST",
}

_FALLBACK_PAYLOAD_KEYS = ("messages", "prompt", "input")


def _parse_concurrency() -> int:
    raw = os.environ.get("ENIF_SERVERLESS_CONCURRENCY", "1").strip()
    try:
        value = int(raw)
    except ValueError:
        return 1
    return value if value > 0 else 1


MAX_CONCURRENCY = _parse_concurrency()


def _build_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    api_key = os.environ.get("ENIF_BOOTSTRAP_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _extract_route_and_payload(
    job_input: Any,
) -> tuple[str, str, dict[str, Any] | None, str | None]:
    if not isinstance(job_input, dict):
        return "", "", None, "Job input must be a JSON object"

    raw_route = job_input.get("openai_route", "/v1/chat/completions")
    if not isinstance(raw_route, str):
        return "", "", None, "Unsupported openai_route"

    route = raw_route.strip()
    method = ALLOWED_ROUTES.get(route)
    if method is None:
        return "", "", None, "Unsupported openai_route"

    if method == "GET":
        return method, route, None, None

    if "openai_input" in job_input and job_input["openai_input"] is not None:
        payload = job_input["openai_input"]
        if not isinstance(payload, dict):
            return "", "", None, "openai_input must be a JSON object"
        return method, route, payload, None

    if any(key in job_input for key in _FALLBACK_PAYLOAD_KEYS):
        payload = {
            k: v
            for k, v in job_input.items()
            if k not in ("openai_route", "openai_input")
        }
        return method, route, payload, None

    return "", "", None, "Missing openai_input"


def _error_payload(resp: httpx.Response) -> dict[str, Any]:
    try:
        body = resp.json()
        if isinstance(body, dict):
            return {"error": body, "status_code": resp.status_code}
    except ValueError:
        pass
    return {"error": resp.text, "status_code": resp.status_code}


async def handler(job: dict[str, Any]) -> AsyncIterator[Any]:
    job_input = job.get("input") if isinstance(job, dict) else None
    method, route, payload, err = _extract_route_and_payload(job_input)
    if err is not None:
        yield {"error": err}
        return

    url = f"{BASE_URL}{route}"
    headers = _build_headers()
    is_stream = (
        method == "POST"
        and isinstance(payload, dict)
        and payload.get("stream") is True
    )

    try:
        client = _get_client()
        if is_stream:
            async with client.stream(
                method, url, json=payload, headers=headers
            ) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    yield _error_payload(resp)
                    return
                async for line in resp.aiter_lines():
                    yield f"{line}\n"
            return

        if method == "GET":
            resp = await client.get(url, headers=headers)
        else:
            resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code >= 400:
            yield _error_payload(resp)
            return

        try:
            yield resp.json()
        except ValueError:
            yield {"error": "Invalid JSON response from enif serve"}
    except httpx.HTTPError as exc:
        yield {"error": f"Upstream request failed: {exc}"}


def concurrency_modifier(_current_concurrency: int) -> int:
    return MAX_CONCURRENCY


if __name__ == "__main__":
    runpod.serverless.start(
        {
            "handler": handler,
            "return_aggregate_stream": True,
            "concurrency_modifier": concurrency_modifier,
        }
    )
