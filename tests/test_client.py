import asyncio
import json
import time

import httpx
import pytest

from whichvalue.bench.client import (
    ADAPTERS,
    MAX_TRIES,
    MODELS,
    OUTPUT_LIMIT,
    Client,
    Stop,
    get_model,
)

GEMMA = MODELS["gemma-4-31b-it"]
FLASH = MODELS["gemini-3.5-flash-lite"]
QWEN = MODELS["qwen/qwen3.8-27b"]


def gemini_ok(text: str = "```sql\nSELECT 1\n```", **usage) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": usage,
        },
    )


def send(handler, model=GEMMA, count=1, **options):
    """Send `count` requests and return the client and the replies or exceptions."""

    async def run():
        client = Client(model, "key", transport=httpx.MockTransport(handler), **options)
        async with client:
            body = ADAPTERS[model.provider].body(model, "system", "user")
            results = await asyncio.gather(
                *(client.send(body, 300) for _ in range(count)), return_exceptions=True
            )
        return client, results

    return asyncio.run(run())


def test_unknown_model_lists_the_known_ones() -> None:
    with pytest.raises(ValueError, match="gemma-4-31b-it.*qwen/qwen3.8-27b"):
        get_model("gemini-3.8-flash")


def test_adapters_send_the_same_text_and_keep_the_key_out_of_the_url() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={})

    send(handler, GEMMA)
    send(handler, QWEN)
    gemini, groq = (json.loads(request.content) for request in seen)

    assert gemini["systemInstruction"]["parts"][0]["text"] == groq["messages"][0]["content"]
    assert gemini["contents"][0]["parts"][0]["text"] == groq["messages"][1]["content"]
    assert seen[0].headers["x-goog-api-key"] == "key"
    assert "key" not in str(seen[0].url)
    assert seen[1].headers["authorization"] == "Bearer key"
    assert gemini["generationConfig"] == {
        "temperature": 0,
        "seed": 0,
        "maxOutputTokens": OUTPUT_LIMIT,
        "thinkingConfig": {"thinkingLevel": "MINIMAL"},
    }
    assert (groq["max_completion_tokens"], groq["reasoning_effort"]) == (OUTPUT_LIMIT, "none")


def test_thought_parts_are_dropped_and_thinking_is_billed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        parts = [{"text": "let me think", "thought": True}, {"text": "SELECT 1"}]
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": parts}}],
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "candidatesTokenCount": 10,
                    "thoughtsTokenCount": 90,
                },
            },
        )

    client, (reply,) = send(handler, FLASH)
    assert reply.text == "SELECT 1"
    assert reply.output_tokens == 100
    assert client.spent == pytest.approx((1000 * 0.30 + 100 * 2.50) / 1e6)


def test_a_reply_without_candidates_is_an_empty_reply() -> None:
    _, (reply,) = send(lambda request: httpx.Response(200, json={}))
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("", 0, 0)


@pytest.mark.parametrize(
    "headers, details",
    [
        ({"retry-after": "0.5"}, []),
        ({}, [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "0.5s"}]),
        ({}, []),
    ],
)
def test_a_429_pauses_every_request_and_is_retried(headers, details) -> None:
    starts = []

    async def handler(request: httpx.Request) -> httpx.Response:
        starts.append(time.monotonic())
        if len(starts) == 1:
            error = {"status": "RESOURCE_EXHAUSTED", "details": details}
            return httpx.Response(429, headers=headers, json={"error": error})
        return gemini_ok()

    # One slot, so the second request waits for the slot and then for the pause.
    _, results = send(handler, count=2, concurrency=1, backoff=0.5)
    assert [r.text for r in results] == ["```sql\nSELECT 1\n```"] * 2
    assert len(starts) == 3
    assert min(starts[1:]) - starts[0] >= 0.2


def test_the_pause_holds_requests_in_other_slots() -> None:
    starts = []

    async def handler(request: httpx.Request) -> httpx.Response:
        starts.append(time.monotonic())
        number = len(starts)
        if number == 1:
            return httpx.Response(429, headers={"retry-after": "0.4"}, json={})
        if number == 2:
            await asyncio.sleep(0.1)  # its slot frees up in the middle of the pause
        return gemini_ok()

    send(handler, count=3, concurrency=2)
    assert len(starts) == 4
    assert all(start - starts[0] >= 0.35 for start in starts[2:])


def test_minute_limits_do_not_use_up_the_tries() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) <= MAX_TRIES + 2:
            return httpx.Response(429, headers={"retry-after": "0"}, json={})
        return gemini_ok()

    _, (reply,) = send(handler)
    assert reply.text
    assert len(calls) == MAX_TRIES + 3


DAILY = {
    "error": {
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"violations": [{"quotaId": "RequestsPerDayPerProject", "quotaValue": "1000"}]}
        ],
    }
}


@pytest.mark.parametrize(
    "model, response",
    [
        (GEMMA, httpx.Response(429, headers={"retry-after": "900"}, json={})),
        (QWEN, httpx.Response(429, headers={"retry-after": "121"}, json={})),
        (GEMMA, httpx.Response(429, json=DAILY)),
        (GEMMA, httpx.Response(402, json={"error": {"status": "RESOURCE_EXHAUSTED"}})),
        (GEMMA, httpx.Response(400, json={"error": {"status": "INVALID_ARGUMENT"}})),
    ],
)
def test_stops_after_one_try(model, response) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return response

    client, results = send(handler, model, count=3, concurrency=1)
    assert len(calls) == 1
    assert all(isinstance(result, Stop) for result in results)
    assert str(response.status_code) in str(results[0])


def test_the_limit_that_was_hit_is_collected() -> None:
    client, _ = send(lambda request: httpx.Response(429, json=DAILY))
    assert client.limits == {"RequestsPerDayPerProject": "1000"}


@pytest.mark.parametrize("failure", ["status", "network"])
def test_a_5xx_or_network_error_gets_eight_tries(failure) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if failure == "network":
            raise httpx.ConnectError("secret detail", request=request)
        return httpx.Response(503, text="upstream")

    _, (result,) = send(handler, backoff=0.0001)
    assert len(calls) == MAX_TRIES
    assert isinstance(result, Stop)
    assert "secret detail" not in str(result)


def test_concurrent_requests_never_pass_the_cost_cap() -> None:
    worst = FLASH.cost(300 / 3, OUTPUT_LIMIT)
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        await asyncio.sleep(0.01)
        return gemini_ok(promptTokenCount=100, candidatesTokenCount=OUTPUT_LIMIT)

    cap = 10.5 * worst
    client, results = send(handler, FLASH, count=20, concurrency=8, max_cost=cap)
    assert len(calls) == 10
    assert client.spent <= cap
    assert sum(isinstance(result, Stop) for result in results) == 10
    assert "cost cap" in str(next(r for r in results if isinstance(r, Stop)))


def test_reservations_are_replaced_by_the_real_cost() -> None:
    worst = FLASH.cost(300 / 3, OUTPUT_LIMIT)
    client, results = send(
        lambda request: gemini_ok(candidatesTokenCount=1),
        FLASH,
        count=20,
        concurrency=8,
        max_cost=2 * worst,
    )
    assert not any(isinstance(result, Exception) for result in results)
    assert client.spent == pytest.approx(20 * FLASH.cost(0, 1))


@pytest.mark.parametrize(
    "error, billed",
    [
        (httpx.ReadTimeout, True),
        (httpx.WriteTimeout, True),
        (httpx.ConnectTimeout, False),
        (httpx.PoolTimeout, False),
    ],
)
def test_a_timeout_after_sending_costs_the_worst_case(error, billed) -> None:
    calls, saved = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            raise error("timed out", request=request)
        return gemini_ok(candidatesTokenCount=1)

    client, (reply,) = send(handler, FLASH, backoff=0.0001, on_unanswered=saved.append)
    worst = FLASH.cost(300 / 3, OUTPUT_LIMIT)
    assert reply.text
    assert saved == ([pytest.approx(worst)] if billed else [])
    assert client.spent == pytest.approx(FLASH.cost(0, 1) + sum(saved))


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(503, headers={"retry-after": "601"}, json={}),
        httpx.Response(500, json={"error": {"details": [{"retryDelay": "3600s"}]}}),
    ],
)
def test_a_long_5xx_delay_stops_at_once(response) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return response

    _, (result,) = send(handler)
    assert len(calls) == 1
    assert isinstance(result, Stop)
    assert "600 seconds" in str(result)


def test_a_null_token_count_is_zero() -> None:
    client, (reply,) = send(
        lambda request: gemini_ok(promptTokenCount=None, thoughtsTokenCount=None), FLASH
    )
    assert (reply.input_tokens, reply.output_tokens, client.spent) == (0, 0, 0)


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"candidates": ["text"]},
        {"candidates": [{"content": {"parts": [{"text": 5}]}}]},
        {"usageMetadata": {"promptTokenCount": "many"}},
    ],
)
def test_a_malformed_reply_stops_cleanly(body) -> None:
    client, (result,) = send(lambda request: httpx.Response(200, json=body), FLASH)
    assert isinstance(result, Stop)
    assert "malformed" in str(result)
    assert client.spent == pytest.approx(FLASH.cost(300 / 3, OUTPUT_LIMIT))


@pytest.mark.parametrize("violations", [["text"], 5, [None, {"quotaId": "PerMinute"}]])
def test_a_429_with_malformed_violations_is_still_retried(violations) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            error = {"details": [{"violations": violations}]}
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": error})
        return gemini_ok()

    _, (reply,) = send(handler)
    assert reply.text
    assert len(calls) == 2


def test_a_503_high_demand_is_retried_until_it_succeeds() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            error = {"status": "UNAVAILABLE", "message": "This model is experiencing high demand."}
            return httpx.Response(503, json={"error": error})
        return gemini_ok()

    _, (reply,) = send(handler, backoff=0.0001)
    assert reply.text
    assert len(calls) == 2


def test_a_200_that_is_not_json_is_charged_once_and_stops() -> None:
    calls, saved = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, text="<html>gateway</html>")

    client, (result,) = send(handler, FLASH, backoff=0.0001, on_unanswered=saved.append)
    worst = FLASH.cost(300 / 3, OUTPUT_LIMIT)
    assert len(calls) == 1
    assert isinstance(result, Stop)
    assert "gateway" not in str(result)
    assert saved == [pytest.approx(worst)]
    assert client.spent == pytest.approx(worst)
