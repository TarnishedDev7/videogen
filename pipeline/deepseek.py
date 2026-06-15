"""Minimal, dependency-free DeepSeek API client.

Uses only the Python standard library (urllib) so there is nothing to pip
install. DeepSeek exposes an OpenAI-compatible Chat Completions endpoint at
https://api.deepseek.com/chat/completions

Models (as of 2026):
  - deepseek-v4-flash  -> fast & cheap (DEFAULT). 1M context, 384K max output.
  - deepseek-v4-pro    -> stronger, ~3x the price.
  - deepseek-chat / deepseek-reasoner -> legacy aliases, deprecated 2026-07-24.

Token note: V4 models default to THINKING mode, which emits extra reasoning
tokens (billed as output). To minimise tokens we disable it by sending the
top-level field {"thinking": {"type": "disabled"}} on every request.

Docs: https://api-docs.deepseek.com/
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class DeepSeekError(RuntimeError):
    """Raised when the API cannot satisfy a request after all retries."""


class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-v4-flash",
        base_url: str = "https://api.deepseek.com",
        timeout: int = 180,
        max_retries: int = 5,
        disable_thinking: bool = True,
    ) -> None:
        if not api_key:
            raise DeepSeekError(
                "No API key. Set DEEPSEEK_API_KEY in your environment or in a .env file."
            )
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        # Non-thinking mode = no reasoning tokens = far fewer output tokens.
        self.disable_thinking = disable_thinking
        # Crude usage accounting so callers can report token spend.
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat(
        self,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        """Single-turn chat completion. Returns the assistant message text."""
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.disable_thinking:
            # Top-level field (the OpenAI SDK's extra_body lands here too).
            payload["thinking"] = {"type": "disabled"}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return self._extract(body)
            except urllib.error.HTTPError as e:
                status = e.code
                detail = e.read().decode("utf-8", "replace")[:500]
                # Self-heal: if the server rejects the thinking param, drop it
                # and retry once (covers API shape differences across versions).
                if status == 400 and "thinking" in payload and "thinking" in detail.lower():
                    payload.pop("thinking", None)
                    continue
                # 429 = rate limit, 5xx = server side -> worth retrying.
                if status == 429 or 500 <= status < 600:
                    last_err = DeepSeekError(f"HTTP {status}: {detail}")
                    self._backoff(attempt)
                    continue
                # other 4xx (bad key, bad request) -> no point retrying.
                raise DeepSeekError(f"HTTP {status}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_err = e
                self._backoff(attempt)
                continue

        raise DeepSeekError(f"Failed after {self.max_retries} attempts: {last_err}")

    def _extract(self, body: dict) -> str:
        usage = body.get("usage") or {}
        self.calls += 1
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise DeepSeekError(f"Unexpected response shape: {json.dumps(body)[:500]}") from e

    def _backoff(self, attempt: int) -> None:
        # Exponential backoff: 2s, 4s, 8s, 16s, ... capped at 30s.
        time.sleep(min(2 ** attempt, 30))

    def usage_summary(self) -> str:
        return (
            f"{self.calls} API calls | "
            f"{self.prompt_tokens:,} prompt tokens | "
            f"{self.completion_tokens:,} completion tokens"
        )
