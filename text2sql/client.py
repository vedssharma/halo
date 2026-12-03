"""A minimal OpenAI-compatible chat client (OpenRouter, Nebius Token Factory, a vLLM server), standard library only."""

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Literal

RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class Reply:
    content: str | None
    reasoning: str | None
    finish_reason: str | None
    completion_tokens: int | None


@dataclass
class ChatClient:
    base_url: str
    model: str
    api_key: str = "EMPTY"
    style: Literal["openai", "openrouter"] = "openai"  # how reasoning effort is sent
    reasoning_effort: str | None = "low"
    temperature: float = 1.0
    max_tokens: int = 4096
    timeout: float = 600.0
    retries: int = 6
    extra_body: dict = field(default_factory=dict)

    @classmethod
    def from_args(cls, args) -> "ChatClient":
        return cls(
            base_url=args.base_url.rstrip("/"),
            model=args.model,
            api_key=os.environ.get(args.api_key_env, "EMPTY") if args.api_key_env else "EMPTY",
            style=args.style,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            extra_body=json.loads(args.extra_body) if args.extra_body else {},
        )

    def complete(self, messages: list[dict], seed: int | None = None) -> Reply:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        if seed is not None:
            body["seed"] = seed
        if self.reasoning_effort:
            if self.style == "openrouter":
                body["reasoning"] = {"effort": self.reasoning_effort}
            else:
                body["reasoning_effort"] = self.reasoning_effort
        data = self._post(body)
        choice = data["choices"][0]
        message = choice.get("message") or {}
        return Reply(
            content=message.get("content"),
            reasoning=message.get("reasoning") or message.get("reasoning_content"),
            finish_reason=choice.get("finish_reason"),
            completion_tokens=(data.get("usage") or {}).get("completion_tokens"),
        )

    def _post(self, body: dict) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read())
                if "choices" in data:
                    return data
                error = RuntimeError(f"no choices in response: {str(data)[:300]}")
            except urllib.error.HTTPError as http_error:
                if http_error.code not in RETRYABLE:
                    raise RuntimeError(f"HTTP {http_error.code}: {http_error.read()[:300]!r}") from http_error
                error = http_error
            except (urllib.error.URLError, TimeoutError, ConnectionError) as network_error:
                error = network_error
            if attempt == self.retries:
                raise RuntimeError(f"request failed after {self.retries + 1} attempts: {error}") from error
            time.sleep(min(60.0, 2.0**attempt) * (0.5 + random.random()))
        raise AssertionError("unreachable")


def add_client_args(parser) -> None:
    group = parser.add_argument_group("model endpoint")
    group.add_argument("--base-url", required=True, help="OpenAI-compatible API root, e.g. http://localhost:8000/v1")
    group.add_argument("--model", required=True, help="model name the endpoint serves")
    group.add_argument("--api-key-env", default="", help="environment variable holding the API key, if one is needed")
    group.add_argument(
        "--style", choices=("openai", "openrouter"), default="openai", help="how reasoning effort is sent"
    )
    group.add_argument("--reasoning-effort", default="low", help="gpt-oss reasoning effort: low, medium or high")
    group.add_argument("--temperature", type=float, default=1.0)
    group.add_argument("--max-tokens", type=int, default=4096)
    group.add_argument("--extra-body", default="", help="JSON merged into every request, e.g. provider routing")
    group.add_argument("--concurrency", type=int, default=16)
