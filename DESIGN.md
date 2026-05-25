# Design decisions

This document explains *why* key architectural choices were made. Understanding the trade-offs is more useful than reading the code alone.

---

## Why an ensemble instead of one model?

Distorted-text captchas are deliberately adversarial. A single model — even a state-of-the-art vision LLM — achieves only ~20–30% accuracy on the hardest examples because:

- Characters are warped, overlapping, or obscured by noise
- Font and distortion style vary per captcha site
- Models have different failure modes (one confuses `B`/`8`, another confuses `0`/`O`)

Running multiple independent models and fusing their outputs gives the ensemble access to different "views" of the same image. When models disagree, the majority wins. When they agree, confidence is high.

---

## Why Needleman-Wunsch for voting?

The naive approach — take the most common string across models — fails when models disagree on length. For example:

```
Model A: K6ND4M   (6 chars)
Model B: K6N04M   (6 chars — confuses D and 04)
Model C: KGN4M    (5 chars — missed one character)
```

A direct string comparison treats Model C's output as completely wrong. NW alignment maps the strings column by column:

```
A: K 6 N D 4 M
B: K 6 N 0 4 M
C: K G N - 4 M
     ↑       ↑
   vote      (gap)
```

Column-wise majority vote: K, 6, N, D→0→N (vote D wins if A+B agree), 4, M → **K6ND4M**. Model C's partial match still contributes 4 correct characters rather than being discarded entirely.

---

## Why raw `openai` client for Kimi, not LangChain?

Kimi-K2.6 is a *reasoning model*: it generates `reasoning_content` (internal chain-of-thought) before producing visible output. This has two consequences:

**1. Token budget.** With a `max_tokens` of 2048, a complex prompt can cause Kimi to exhaust the budget entirely on reasoning, returning an empty `content` field. The solution is to use a single, ultra-concise prompt and send only one image. LangChain's abstraction makes this difficult to tune precisely.

**2. ThreadPoolExecutor overhead.** LangChain's `ChatOpenAI.invoke()` creates a new asyncio event loop per call when running inside a thread pool, causing ~20× latency overhead. The raw `openai.OpenAI` client is synchronous and has no event-loop dependency.

The module also implements a `reasoning_content` fallback: if `finish_reason == "length"`, it parses the reasoning text with two regex patterns to recover the answer without an additional API call.

---

## Why raw `httpx` for Claude, not LangChain?

Claude is deployed on the **Anthropic Foundry** endpoint on Azure. This endpoint uses the Anthropic Messages API format — not the Azure OpenAI format that LangChain's `AzureChatOpenAI` expects. There is no first-party LangChain integration for this endpoint.

Using raw `httpx` also gives full control over:

- **Retry logic** — the loop reads the `retry-after` response header and adds jitter per attempt
- **SSL** — corporate environments often use Zscaler or similar proxies that intercept TLS; `httpx.Client(verify=cert_path)` handles this cleanly
- **Streaming** — not needed here, but the raw client makes it straightforward to add

---

## Why LangChain for GPT-4o?

GPT-4o is accessed via the standard Azure OpenAI endpoint, which LangChain's `AzureChatOpenAI` supports natively. Since GPT-4o is not a reasoning model, LangChain's overhead is acceptable here, and the abstraction provides automatic retries and structured output parsing.

GPT-4o is also used for type classification (`detect_captcha_type`) when ddddocr's heuristic is ambiguous — a lightweight task where the LangChain wrapper is convenient.

---

## Why ddddocr first?

ddddocr is a local model — no network call, no API key, sub-100 ms inference. It handles the two cheapest paths:

1. **Type detection:** if OCR output matches `\d+ op \d+`, it's math — no LLM call needed.
2. **First guess for text captchas:** its output seeds the voting pool even when it's wrong, because the confusion-map expansion generates nearby candidates that the correct answer is often among.

If ddddocr's guess is the same as the ensemble consensus, the system effectively got the answer for free.

---

## Why confusion-map expansion?

After voting, the top candidate is expanded with visually similar character substitutions (S↔5, Z↔2, B↔8, 0↔O, …). This produces a candidate pool of 20–60 strings from a single model output.

The practical effect: when used in a retry loop, the correct answer is often already in the pool from attempt 1. The caller can try the top 3–5 candidates per attempt rather than one, multiplying effective throughput without additional API calls.

---

## Why `safe_eval_math` instead of `eval()`?

`eval()` on user-supplied or API-returned strings is a security risk. `_safe_eval_math` uses a whitelist approach:

1. A regex extracts exactly two integers and one operator character.
2. The operator character is looked up in `_SAFE_OPS`, a dict mapping to `operator.add`, `operator.mul`, etc.
3. The function is called directly — no string interpretation at runtime.

If the regex doesn't match, the function returns `None` and the LLM models handle the captcha instead.

---

## Retry strategy for rate-limited APIs

Both Claude and Kimi can return `429 Too Many Requests` or `5xx` errors under load. The retry loop:

1. Reads the `retry-after` header if present and uses it as the base wait time.
2. Falls back to exponential backoff: `min(2 × 2^attempt, 120)` seconds.
3. Adds a per-attempt jitter (`min(attempt × 10, 60)`) when using `retry-after`, so retries from multiple concurrent threads don't all hammer the endpoint simultaneously.
4. Gives up after 6 attempts and returns an empty list (the caller's retry loop will try again with a fresh image).

---

## Threading model

```
Main thread
    └─ ThreadPoolExecutor(max_workers=3)
           ├─ _run_kimi()    → thread 1
           ├─ _run_claude()  → thread 2
           └─ _run_gpt4o()   → thread 3
```

`as_completed(futures, timeout=45)` collects results as they arrive. `future.result(timeout=5)` adds a per-future guard so a hung model doesn't block the others from contributing. If `TimeoutError` fires on the outer loop, the module proceeds with whatever results are already in `all_guesses`.

This means: if two of three models succeed and one hangs, the system still produces a ranked answer rather than waiting forever or returning empty.
