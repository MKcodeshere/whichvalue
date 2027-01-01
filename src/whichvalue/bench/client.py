"""Gemini and Groq: one request per call, with retries, pauses and a cost cap.

Only the HTTP code, the error status and the quota fields of a failed call are ever kept:
error messages can hold account details.
"""

import asyncio
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

OUTPUT_LIMIT = 2048
CHARS_PER_TOKEN_RESERVED = 3  # the measured mean is 3.65, so a reservation errs high
MAX_TRIES = 8  # for a 5xx or a network error
STALL_SECONDS = 600.0  # stop when no request succeeds for this long
GROQ_DAILY_SECONDS = 120.0  # a longer wait means a daily limit
BACKOFF_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 60.0
SAFE_FIELD = re.compile(r"[\w.\-]{1,120}")


@dataclass(frozen=True)
class Model:
    name: str
    provider: str  # gemini or groq
    input_price: float  # dollars per million tokens
    output_price: float
    price_date: str
    thinking: str

    def cost(self, input_tokens: float, output_tokens: float) -> float:
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1e6


MODELS = {
    model.name: model
    for model in (
        Model("gemma-4-31b-it", "gemini", 0.0, 0.0, "2027-01-01", "MINIMAL"),
        Model("gemini-3.5-flash-lite", "gemini", 0.30, 2.50, "2027-01-01", "MINIMAL"),
        Model("gemma-4-26b-a4b-it", "gemini", 0.0, 0.0, "2027-01-01", "MINIMAL"),
        Model("qwen/qwen3.8-27b", "groq", 0.80, 4.00, "2027-01-01", "none"),
    )
}


def get_model(name: str) -> Model:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}. Known models: {', '.join(MODELS)}")
    return MODELS[name]


@dataclass(frozen=True)
class Reply:
    text: str  # empty when the provider returned no candidate or no text
    finish_reason: str
    input_tokens: int
    output_tokens: int  # billed, with thinking tokens
    latency: float


class Stop(Exception):
    """The run cannot go on now. The message and the advice are safe to print."""

    def __init__(self, reason: str, advice: str = "") -> None:
        super().__init__(reason)
        self.advice = advice  # what to change before running again


def _count(value: object) -> int:
    """A token count. A missing or null count is 0."""
    if value is None:
        return 0
    if not isinstance(value, int):
        raise TypeError("a token count is not a number")
    return value


def _text(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError("the reply text is not a string")
    return value


def _gemini_body(model: Model, system: str, user: str) -> dict:
    return {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": 0,
            "seed": 0,
            "maxOutputTokens": OUTPUT_LIMIT,
            "thinkingConfig": {"thinkingLevel": model.thinking},
        },
    }


def _gemini_reply(data: dict, latency: float) -> Reply:
    candidate = (data.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    usage = data.get("usageMetadata") or {}
    return Reply(
        "".join(_text(part.get("text")) for part in parts if not part.get("thought")),
        candidate.get("finishReason") or "",
        _count(usage.get("promptTokenCount")),
        _count(usage.get("candidatesTokenCount")) + _count(usage.get("thoughtsTokenCount")),
        latency,
    )


def _groq_body(model: Model, system: str, user: str) -> dict:
    return {
        "model": model.name,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "seed": 0,
        "max_completion_tokens": OUTPUT_LIMIT,
        "reasoning_effort": model.thinking,
    }


def _groq_reply(data: dict, latency: float) -> Reply:
    choice = (data.get("choices") or [{}])[0]
    usage = data.get("usage") or {}
    return Reply(
        _text((choice.get("message") or {}).get("content")),
        choice.get("finish_reason") or "",
        _count(usage.get("prompt_tokens")),
        _count(usage.get("completion_tokens")),
        latency,
    )


@dataclass(frozen=True)
class Adapter:
    key_env: str
    url: Callable[[Model], str]
    headers: Callable[[str], dict[str, str]]
    body: Callable[[Model, str, str], dict]
    reply: Callable[[dict, float], Reply]


ADAPTERS = {
    "gemini": Adapter(
        "GEMINI_API_KEY",
        lambda model: (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model.name}:generateContent"
        ),
        lambda key: {"x-goog-api-key": key},
        _gemini_body,
        _gemini_reply,
    ),
    "groq": Adapter(
        "GROQ_API_KEY",
        lambda model: "https://api.groq.com/openai/v1/chat/completions",
        lambda key: {"Authorization": f"Bearer {key}"},
        _groq_body,
        _groq_reply,
    ),
}


def _safe(value: object) -> str:
    text = str(value)
    return text if SAFE_FIELD.fullmatch(text) else ""


def _error_fields(response: httpx.Response) -> tuple[str, float | None, dict[str, str]]:
    """(status, stated delay in seconds, quota id to quota value) of a failed response."""
    try:
        error = response.json()["error"]
        status = _safe(error.get("status") or error.get("code") or "")
        details = [d for d in error.get("details") or [] if isinstance(d, dict)]
    except (ValueError, KeyError, TypeError, AttributeError):
        status, details = "", []

    quotas = {
        _safe(v["quotaId"]): _safe(v.get("quotaValue", ""))
        for d in details
        if isinstance(d.get("violations"), list)
        for v in d["violations"]
        if isinstance(v, dict) and _safe(v.get("quotaId", ""))
    }
    stated = [response.headers.get("retry-after")]
    stated += [str(d["retryDelay"]).removesuffix("s") for d in details if "retryDelay" in d]
    for text in stated:
        try:
            return status, max(0.0, float(text)), quotas
        except (TypeError, ValueError):
            continue
    return status, None, quotas


class Client:
    """Sends request bodies of one model, at most `concurrency` at a time.

    `spent` is what the run folder has already cost. A request that may be billed without a
    reply adds its worst case, which `on_unanswered` receives so that it can be saved.
    `limits` collects the quota ids that were hit. After the first `Stop`, no further
    request is sent.
    """

    def __init__(
        self,
        model: Model,
        key: str,
        *,
        concurrency: int = 8,
        max_cost: float = 10.0,
        spent: float = 0.0,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff: float = BACKOFF_SECONDS,
        on_unanswered: Callable[[float], None] = lambda cost: None,
    ) -> None:
        self.model = model
        self.spent = spent
        self.limits: dict[str, str] = {}
        self._adapter = ADAPTERS[model.provider]
        self._max_cost = max_cost
        self._backoff = backoff
        self._on_unanswered = on_unanswered
        self._reserved: dict[object, float] = {}
        self._slots = asyncio.Semaphore(concurrency)
        self._settled = asyncio.Event()
        self._stopped = asyncio.Event()
        self._reason = ""
        self._advice = ""
        self._resume_at = 0.0
        self._last_success = time.monotonic()
        self._http = httpx.AsyncClient(
            headers=self._adapter.headers(key), timeout=300.0, transport=transport
        )

    async def __aenter__(self) -> "Client":
        self._last_success = time.monotonic()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._http.aclose()

    async def send(self, body: dict, characters: int) -> Reply:
        """The reply to one request body whose messages hold `characters` characters."""
        worst = self.model.cost(characters / CHARS_PER_TOKEN_RESERVED, OUTPUT_LIMIT)
        async with self._slots:
            failures = limited = 0
            while True:
                ticket = await self._reserve(worst)
                try:
                    started = time.monotonic()
                    try:
                        response = await self._http.post(
                            self._adapter.url(self.model), json=body
                        )
                        latency = time.monotonic() - started
                        if response.status_code == 200:
                            data = response.json()
                            try:
                                reply = self._adapter.reply(data, latency)
                            except (TypeError, AttributeError, KeyError, IndexError):
                                self._charge(worst)  # answered, so it may be billed
                                self._stop("HTTP 200 with a malformed reply")
                            self.spent += self.model.cost(
                                reply.input_tokens, reply.output_tokens
                            )
                            self._last_success = time.monotonic()
                            return reply
                    except (httpx.RequestError, ValueError) as exc:  # ValueError: not JSON
                        response, problem = None, type(exc).__name__
                        # The request left before the timeout, so the provider may bill it.
                        if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout)):
                            self._charge(worst)
                finally:
                    del self._reserved[ticket]
                    self._settled.set()

                if response is not None and response.status_code == 429:
                    self._pause(response, limited)
                    limited += 1
                    continue
                if response is not None:
                    status, delay, _ = _error_fields(response)
                    problem = f"HTTP {response.status_code} {status}".strip()
                    if response.status_code == 402:
                        self._stop(problem, f"add credits or {self._other_key()}")
                    if response.status_code < 500:
                        self._stop(problem)
                    if delay is not None and delay > STALL_SECONDS:
                        self._stop(f"{problem}: retry after more than {STALL_SECONDS:g} seconds")
                else:
                    delay = None
                failures += 1
                if failures >= MAX_TRIES:
                    self._stop(f"{problem} after {MAX_TRIES} tries")
                await self._sleep(self._wait_for(delay, failures - 1))

    def _charge(self, worst: float) -> None:
        self.spent += worst
        self._on_unanswered(worst)

    async def _reserve(self, worst: float) -> object:
        """Wait out any pause, then set the worst-case cost aside."""
        while True:
            if self._stopped.is_set():
                raise Stop(self._reason, self._advice)
            pause = self._resume_at - time.monotonic()
            if pause > 0:
                await self._sleep(pause)
                continue
            if self.spent + sum(self._reserved.values()) + worst <= self._max_cost:
                ticket = object()
                self._reserved[ticket] = worst
                return ticket
            if not self._reserved:
                self._stop(
                    f"the cost cap of ${self._max_cost:g} is reached",
                    "raise --max-cost in the command below first: "
                    "unchanged, it stops at the cap again",
                )
            self._settled.clear()
            await self._settled.wait()

    def _pause(self, response: httpx.Response, limited: int) -> None:
        """Hold every request after a 429, or stop when waiting cannot help."""
        status, delay, quotas = _error_fields(response)
        self.limits |= quotas
        daily = any("PerDay" in quota for quota in quotas)
        longest = GROQ_DAILY_SECONDS if self.model.provider == "groq" else STALL_SECONDS
        if daily or (delay is not None and delay > longest):
            self._stop(
                f"HTTP 429 {status}: daily limit",
                f"wait for the daily reset or {self._other_key()}",
            )
        if time.monotonic() - self._last_success > STALL_SECONDS:
            self._stop(f"HTTP 429 {status}: no request succeeded for {STALL_SECONDS:g} seconds")
        self._resume_at = max(self._resume_at, time.monotonic() + self._wait_for(delay, limited))

    def _wait_for(self, delay: float | None, attempt: int) -> float:
        if delay is not None:
            return delay
        longest = min(MAX_BACKOFF_SECONDS, self._backoff * 2 ** min(attempt, 10))
        return longest * random.uniform(0.5, 1.0)

    async def _sleep(self, seconds: float) -> None:
        """Sleep, but wake at once when the run stops."""
        try:
            await asyncio.wait_for(self._stopped.wait(), seconds)
        except TimeoutError:
            pass

    def _other_key(self) -> str:
        flag = " (--key-env NAME)" if self.model.provider == "gemini" else ""
        return f"use another key{flag}"

    def _stop(self, reason: str, advice: str = "") -> None:
        if not self._stopped.is_set():
            self._reason, self._advice = reason, advice
            self._stopped.set()
        raise Stop(self._reason, self._advice)
