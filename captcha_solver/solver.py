"""Core captcha solver: 4-model AI ensemble with alignment-based voting.

Models used
-----------
1. ddddocr          — local OCR, no API call, fast
2. Kimi-K2.6        — raw openai client (low overhead in ThreadPoolExecutor)
3. Claude Opus 4.6  — via Anthropic Foundry on Azure (raw httpx)
4. GPT-4o           — via LangChain AzureChatOpenAI

All three AI models run in parallel via ThreadPoolExecutor.
Results are merged with Needleman-Wunsch alignment and majority voting.

Setup
-----
Copy .env.example → .env, fill in your API credentials, then::

    from dotenv import load_dotenv; load_dotenv()
    from captcha_solver import solve_captcha

    guesses = solve_captcha(image_b64)
"""
from __future__ import annotations

import base64
import operator
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import ddddocr
import httpx
from langchain_core.messages import HumanMessage
from langchain_openai import AzureChatOpenAI
from PIL import Image, ImageFilter, ImageOps

from captcha_solver.config import (
    ANTHROPIC_FOUNDRY_BASE_URL,
    AZURE_DEPLOYMENT_CLAUDE,
    AZURE_OPENAI_API_KEY,
    AZURE_AI_SERVICES_ENDPOINT,
    KIMI_DEPLOYMENT,
    SSL_CERT_PATH,
    get_vision_model,
)
from captcha_solver.prompts import (
    CLASSIFY_PROMPT,
    CONFUSION_MAP,
    KIMI_MATH_CAPTCHA_PROMPT,
    KIMI_TEXT_CAPTCHA_PROMPT,
    MATH_CAPTCHA_PROMPT,
    TEXT_CAPTCHA_PROMPT,
)

# ---------------------------------------------------------------------------
# ddddocr singleton
# ---------------------------------------------------------------------------

_ddddocr_instance: ddddocr.DdddOcr | None = None


def _get_ddddocr() -> ddddocr.DdddOcr:
    global _ddddocr_instance
    if _ddddocr_instance is None:
        _ddddocr_instance = ddddocr.DdddOcr(show_ad=False)
    return _ddddocr_instance


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------


def _preprocess_captcha(image_b64: str) -> str:
    """Preprocess captcha: grayscale → autocontrast → threshold → 3x upscale."""
    raw_bytes = base64.b64decode(image_b64)
    img = Image.open(BytesIO(raw_bytes)).convert("L")
    img = ImageOps.autocontrast(img)
    img = img.point(lambda p: 255 if p > 127 else 0)
    img = img.filter(ImageFilter.MedianFilter(size=3))
    w, h = img.size
    img = img.resize((w * 3, h * 3), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Output parsing helpers
# ---------------------------------------------------------------------------


def _parse_guesses(raw_text: str, max_len: int = 10) -> list[str]:
    """Extract clean uppercase alphanumeric candidate strings from model output."""
    if not raw_text:
        return []
    lines = raw_text.strip().upper().splitlines()
    guesses: list[str] = []
    for line in lines:
        cleaned = "".join(c for c in line if c.isalnum())
        if 2 <= len(cleaned) <= max_len:
            guesses.append(cleaned)
    seen: set[str] = set()
    unique: list[str] = []
    for g in guesses:
        if g not in seen:
            seen.add(g)
            unique.append(g)
    return unique


def _expand_with_confusions(guess: str) -> list[str]:
    """Generate candidate strings by substituting visually similar characters."""
    candidates = [guess]
    for i, ch in enumerate(guess):
        for alt in CONFUSION_MAP.get(ch, []):
            variant = guess[:i] + alt + guess[i + 1 :]
            if variant not in candidates:
                candidates.append(variant)
    return candidates


# ---------------------------------------------------------------------------
# Needleman-Wunsch alignment & voting
# ---------------------------------------------------------------------------


def _nw_align(a: str, b: str) -> tuple[str, str]:
    """Global sequence alignment (Needleman-Wunsch) for two strings."""
    match_score = 2
    mismatch = -1
    gap = -1

    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i * gap
    for j in range(n + 1):
        dp[0][j] = j * gap

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            score = match_score if a[i - 1] == b[j - 1] else mismatch
            dp[i][j] = max(
                dp[i - 1][j - 1] + score,
                dp[i - 1][j] + gap,
                dp[i][j - 1] + gap,
            )

    aligned_a, aligned_b = [], []
    i, j = m, n
    while i > 0 and j > 0:
        score = match_score if a[i - 1] == b[j - 1] else mismatch
        if dp[i][j] == dp[i - 1][j - 1] + score:
            aligned_a.append(a[i - 1])
            aligned_b.append(b[j - 1])
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + gap:
            aligned_a.append(a[i - 1])
            aligned_b.append("-")
            i -= 1
        else:
            aligned_a.append("-")
            aligned_b.append(b[j - 1])
            j -= 1
    while i > 0:
        aligned_a.append(a[i - 1])
        aligned_b.append("-")
        i -= 1
    while j > 0:
        aligned_a.append("-")
        aligned_b.append(b[j - 1])
        j -= 1

    return "".join(reversed(aligned_a)), "".join(reversed(aligned_b))


def _align_and_vote(guesses: list[str]) -> str:
    """Align all guess strings with NW and vote on each column."""
    if not guesses:
        return ""
    if len(guesses) == 1:
        return guesses[0]

    aligned = [guesses[0]]
    ref = guesses[0]
    for g in guesses[1:]:
        a_ref, a_g = _nw_align(ref, g)
        aligned = [a_ref if i == 0 else aligned[i] for i in range(len(aligned))]
        aligned.append(a_g)
        ref = a_ref

    result = []
    max_len = max(len(s) for s in aligned)
    for pos in range(max_len):
        votes: list[str] = []
        for s in aligned:
            if pos < len(s) and s[pos] != "-":
                votes.append(s[pos])
        if votes:
            result.append(Counter(votes).most_common(1)[0][0])
    return "".join(result)


def _vote_on_guesses(
    all_guesses: dict[str, list[str]], captcha_length: int = 6
) -> list[str]:
    """Merge guesses from all models into a ranked candidate list.

    Strategy:
    1. Collect raw guesses from each model.
    2. Expand each guess with confusion-map variants.
    3. Align and vote to produce a consensus answer.
    4. Rank by vote count; return top candidates.
    """
    flat_raw: list[str] = []
    for guesses in all_guesses.values():
        flat_raw.extend(guesses)

    if not flat_raw:
        return []

    length_filtered = [
        g for g in flat_raw if abs(len(g) - captcha_length) <= 1
    ] or flat_raw

    consensus = _align_and_vote(length_filtered)
    if consensus:
        consensus = consensus[:captcha_length]

    expanded: list[str] = []
    for g in length_filtered:
        expanded.extend(_expand_with_confusions(g))
    if consensus:
        expanded.extend(_expand_with_confusions(consensus))

    counter = Counter(expanded)
    ranked = [g for g, _ in counter.most_common()]

    if consensus and consensus not in ranked:
        ranked.insert(0, consensus)
    elif consensus and ranked[0] != consensus:
        ranked.remove(consensus)
        ranked.insert(0, consensus)

    return ranked


# ---------------------------------------------------------------------------
# Per-model solvers (text captcha)
# ---------------------------------------------------------------------------


def _solve_with_ddddocr(original_b64: str, processed_b64: str | None = None) -> list[str]:
    """Solve captcha using local ddddocr OCR."""
    ocr = _get_ddddocr()
    results: list[str] = []
    for b64 in ([original_b64] + ([processed_b64] if processed_b64 else [])):
        try:
            raw_bytes = base64.b64decode(b64)
            text = ocr.classification(raw_bytes)
            cleaned = "".join(c for c in text.upper() if c.isalnum())
            if cleaned and cleaned not in results:
                results.append(cleaned)
        except Exception:
            pass
    return results


def _solve_with_langchain(
    model: AzureChatOpenAI,
    processed_b64: str,
    original_b64: str,
    prompt: str,
) -> list[str]:
    """Solve captcha using a LangChain Azure vision model (GPT-4o)."""
    msg = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{processed_b64}"},
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{original_b64}"},
            },
        ]
    )
    response = model.invoke([msg])
    return _parse_guesses(response.content)


def _solve_with_kimi_raw(
    processed_b64: str, original_b64: str, captcha_length: int = 6,
) -> list[str]:
    """Solve captcha using Kimi-K2.6 via raw OpenAI client.

    Uses the raw openai client instead of LangChain ChatOpenAI because
    LangChain's invoke() has ~20x overhead when called from
    ThreadPoolExecutor.
    Sends only a single image with an ultra-concise prompt to keep Kimi's
    thinking tokens (reasoning_content) under control — detailed prompts or
    multiple images cause Kimi to exhaust max_tokens on reasoning alone.

    If the model exhausts max_tokens on reasoning (finish_reason='length',
    empty content), extracts the answer from reasoning_content as a fallback.
    """
    import openai

    base_url = AZURE_AI_SERVICES_ENDPOINT.rstrip("/") + "/openai/v1/"
    client = openai.OpenAI(base_url=base_url, api_key=AZURE_OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=KIMI_DEPLOYMENT,
        temperature=0,
        max_tokens=2048,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": KIMI_TEXT_CAPTCHA_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{original_b64}"},
                    },
                ],
            },
        ],
    )
    text = (resp.choices[0].message.content or "").strip().upper()

    # Fallback: if reasoning exhausted max_tokens, extract from reasoning_content
    if not text and resp.choices[0].finish_reason == "length":
        msg = resp.choices[0].message
        reasoning = getattr(msg, "model_extra", {}).get("reasoning_content", "")
        if reasoning:
            import re as _re

            # Pattern 1: "text should be: XXXXX" or "text is: XXXXX"
            m = _re.search(
                r"(?:text (?:should |is |reads? )|answer[: ]+)([A-Z0-9]{3,10})",
                reasoning.upper(),
            )
            if m:
                text = m.group(1)
            else:
                # Pattern 2: extract individual chars from reasoning
                chars = _re.findall(r'"([A-Z0-9])"', reasoning.upper())
                if len(chars) >= 4:
                    text = "".join(chars[:captcha_length])

    cleaned = "".join(c for c in text if c.isalnum())
    return [cleaned] if cleaned else []


def _solve_with_claude_rest(
    processed_b64: str, original_b64: str, prompt: str,
) -> list[str]:
    """Solve captcha using Claude Opus 4.6 via Anthropic Foundry on Azure."""
    verify: bool | str = SSL_CERT_PATH if SSL_CERT_PATH and os.path.exists(SSL_CERT_PATH) else True

    base = ANTHROPIC_FOUNDRY_BASE_URL.rstrip("/")
    url = f"{base}/v1/messages"
    headers = {
        "Authorization": f"Bearer {AZURE_OPENAI_API_KEY}",
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    payload = {
        "model": AZURE_DEPLOYMENT_CLAUDE,
        "max_tokens": 256,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": processed_b64,
                        },
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": original_b64,
                        },
                    },
                ],
            }
        ],
    }
    with httpx.Client(verify=verify, timeout=30.0) as client:
        for _attempt in range(6):
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 429 or resp.status_code >= 500:
                import time as _time

                wait = min(2 * (2 ** _attempt), 120)
                retry_after = resp.headers.get("retry-after")
                if retry_after:
                    try:
                        wait = float(retry_after) + min(_attempt * 10, 60)
                    except ValueError:
                        pass
                print(f"[captcha] {resp.status_code} — retrying in {wait:.0f}s...")
                _time.sleep(wait)
                continue
            if resp.status_code != 200:
                print(f"[captcha] Claude API error {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
                break
            data = resp.json()
            text_parts = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
            return _parse_guesses("\n".join(text_parts))
    return []


# ---------------------------------------------------------------------------
# Captcha type detection
# ---------------------------------------------------------------------------

_MATH_EXPR_RE = re.compile(r"(\d+)\s*([+\-*xX×÷/])\s*(\d+)")

_SAFE_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "x": operator.mul,
    "X": operator.mul,
    "×": operator.mul,
    "÷": operator.floordiv,
    "/": operator.floordiv,
}


def _safe_eval_math(expr_str: str) -> str | None:
    """Safely evaluate a simple math expression (digit op digit)."""
    m = _MATH_EXPR_RE.search(expr_str)
    if not m:
        return None
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    fn = _SAFE_OPS.get(op)
    if fn is None:
        return None
    try:
        return str(fn(a, b))
    except (ZeroDivisionError, ValueError):
        return None


def detect_captcha_type(original_b64: str) -> str:
    """Detect whether a captcha image is text or math. Returns 'text' or 'math'."""
    # 1. Local heuristic: ddddocr OCR (raw image works better)
    try:
        ocr = _get_ddddocr()
        raw_bytes = base64.b64decode(original_b64)
        ocr_text = ocr.classification(raw_bytes)
        print(f"[captcha-detect] ddddocr raw: '{ocr_text}'")

        if _MATH_EXPR_RE.search(ocr_text):
            print("[captcha-detect] Heuristic -> MATH")
            return "math"

        if any(ch in ocr_text for ch in "+-×÷"):
            print("[captcha-detect] Heuristic (operator found) -> MATH")
            return "math"

        cleaned = "".join(c for c in ocr_text if c.isalnum())
        if len(cleaned) >= 4:
            print("[captcha-detect] Heuristic (long alphanum) -> TEXT")
            return "text"
    except Exception as e:
        print(f"[captcha-detect] ddddocr error: {e}")

    # 2. LLM fallback
    try:
        print("[captcha-detect] Heuristic uncertain, asking LLM...")
        model = get_vision_model()
        msg = HumanMessage(
            content=[
                {"type": "text", "text": CLASSIFY_PROMPT},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{original_b64}"},
                },
            ]
        )
        response = model.invoke([msg])
        answer = response.content.strip().upper()
        print(f"[captcha-detect] LLM says: '{answer}'")
        if "MATH" in answer:
            return "math"
        return "text"
    except Exception as e:
        print(f"[captcha-detect] LLM fallback error: {e}, defaulting to text")
        return "text"


# ---------------------------------------------------------------------------
# Math captcha solver
# ---------------------------------------------------------------------------


def _solve_math_with_langchain(model: AzureChatOpenAI, original_b64: str) -> list[str]:
    """Solve math captcha using a LangChain vision model."""
    msg = HumanMessage(
        content=[
            {"type": "text", "text": MATH_CAPTCHA_PROMPT},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{original_b64}"},
            },
        ]
    )
    response = model.invoke([msg])
    text = response.content.strip()
    nums = re.findall(r"-?\d+", text)
    return nums[:3] if nums else []


def _solve_math_with_kimi_raw(original_b64: str) -> list[str]:
    """Solve math captcha using Kimi-K2.6 via raw OpenAI client."""
    import openai

    base_url = AZURE_AI_SERVICES_ENDPOINT.rstrip("/") + "/openai/v1/"
    client = openai.OpenAI(base_url=base_url, api_key=AZURE_OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=KIMI_DEPLOYMENT,
        temperature=0,
        max_tokens=2048,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": KIMI_MATH_CAPTCHA_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{original_b64}"},
                    },
                ],
            },
        ],
    )
    text = (resp.choices[0].message.content or "").strip()

    # Fallback: extract from reasoning if content is empty
    if not text and resp.choices[0].finish_reason == "length":
        msg = resp.choices[0].message
        reasoning = getattr(msg, "model_extra", {}).get("reasoning_content", "")
        if reasoning:
            nums = re.findall(r"(?:answer|result|equals?)[^\d]*(-?\d+)", reasoning.lower())
            if nums:
                return nums[:1]

    nums = re.findall(r"-?\d+", text)
    return nums[:3] if nums else []


def _solve_math_with_claude_rest(original_b64: str) -> list[str]:
    """Solve math captcha using Claude Opus 4.6 via Anthropic Foundry."""
    verify: bool | str = SSL_CERT_PATH if SSL_CERT_PATH and os.path.exists(SSL_CERT_PATH) else True

    base = ANTHROPIC_FOUNDRY_BASE_URL.rstrip("/")
    url = f"{base}/v1/messages"
    headers = {
        "Authorization": f"Bearer {AZURE_OPENAI_API_KEY}",
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    payload = {
        "model": AZURE_DEPLOYMENT_CLAUDE,
        "max_tokens": 64,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": MATH_CAPTCHA_PROMPT},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": original_b64,
                        },
                    },
                ],
            }
        ],
    }
    with httpx.Client(verify=verify, timeout=30.0) as client:
        for _attempt in range(6):
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 429 or resp.status_code >= 500:
                import time as _time

                wait = min(2 * (2 ** _attempt), 120)
                retry_after = resp.headers.get("retry-after")
                if retry_after:
                    try:
                        wait = float(retry_after) + min(_attempt * 10, 60)
                    except ValueError:
                        pass
                print(f"[captcha] {resp.status_code} — retrying in {wait:.0f}s...")
                _time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        data = resp.json()
        text_parts = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        text = "\n".join(text_parts).strip()
        nums = re.findall(r"-?\d+", text)
        return nums[:3] if nums else []


def _solve_math_captcha(screenshot_b64: str) -> list[str]:
    """Solve math captcha using ddddocr + 3-model AI ensemble with voting.

    Strategy:
    1. ddddocr OCR → safe_eval_math (fast, no API call)
    2. Kimi-K2.6, Claude Opus 4.6, GPT-4o in parallel → extract numeric answer
    3. Majority vote across all answers
    """
    all_answers: dict[str, list[str]] = {}

    try:
        ocr = _get_ddddocr()
        raw_bytes = base64.b64decode(screenshot_b64)
        ocr_text = ocr.classification(raw_bytes)
        result = _safe_eval_math(ocr_text)
        if result:
            all_answers["ddddocr"] = [result]
            print(f"[math-captcha] ddddocr: '{ocr_text}' -> {result}")
        else:
            print(f"[math-captcha] ddddocr: '{ocr_text}' (couldn't eval)")
    except Exception as e:
        print(f"[math-captcha] ddddocr error: {e}")

    def _run_kimi():
        try:
            return _solve_math_with_kimi_raw(screenshot_b64)
        except Exception as e:
            print(f"[math-captcha] Kimi-K2.6 error: {e}")
            return []

    def _run_claude():
        try:
            return _solve_math_with_claude_rest(screenshot_b64)
        except Exception as e:
            print(f"[math-captcha] Claude error: {e}")
            return []

    def _run_gpt4o():
        try:
            m = get_vision_model()
            return _solve_math_with_langchain(m, screenshot_b64)
        except Exception as e:
            print(f"[math-captcha] GPT-4o error: {e}")
            return []

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(_run_kimi): "kimi-k2.6",
            executor.submit(_run_claude): "claude-opus-4-6",
            executor.submit(_run_gpt4o): "gpt-4o",
        }
        try:
            for future in as_completed(futures, timeout=45):
                model_name = futures[future]
                try:
                    answers = future.result(timeout=5)
                    all_answers[model_name] = answers
                    print(f"[math-captcha] {model_name}: {answers}")
                except Exception as e:
                    print(f"[math-captcha] {model_name} failed: {e}")
        except TimeoutError:
            for f, name in futures.items():
                if name not in all_answers:
                    print(f"[math-captcha] {name} timed out")

    flat = [a for answers in all_answers.values() for a in answers]
    if not flat:
        return [""]

    counter = Counter(flat)
    ranked = [ans for ans, _ in counter.most_common()]
    print(f"[math-captcha] Ranked answers: {ranked}")
    return ranked


# ---------------------------------------------------------------------------
# Text captcha solver
# ---------------------------------------------------------------------------


def _solve_text_captcha(screenshot_b64: str, captcha_length: int = 6) -> list[str]:
    """Solve text captcha using 4-model ensemble with voting."""
    processed_b64 = _preprocess_captcha(screenshot_b64)
    prompt = TEXT_CAPTCHA_PROMPT.format(captcha_length=captcha_length)

    all_guesses: dict[str, list[str]] = {}

    try:
        ddddocr_guesses = _solve_with_ddddocr(screenshot_b64, processed_b64)
        all_guesses["ddddocr"] = ddddocr_guesses
        print(f"[captcha] ddddocr: {ddddocr_guesses}")
    except Exception as e:
        print(f"[captcha] ddddocr error: {e}")
        all_guesses["ddddocr"] = []

    def _run_kimi():
        try:
            return _solve_with_kimi_raw(processed_b64, screenshot_b64, captcha_length)
        except Exception as e:
            print(f"[captcha] Kimi-K2.6 error: {e}")
            return []

    def _run_claude():
        try:
            return _solve_with_claude_rest(processed_b64, screenshot_b64, prompt)
        except Exception as e:
            print(f"[captcha] Claude Opus 4.6 error: {e}")
            return []

    def _run_gpt4o():
        try:
            m = get_vision_model()
            return _solve_with_langchain(m, processed_b64, screenshot_b64, prompt)
        except Exception as e:
            print(f"[captcha] GPT-4o error: {e}")
            return []

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(_run_kimi): "kimi-k2.6",
            executor.submit(_run_claude): "claude-opus-4-6",
            executor.submit(_run_gpt4o): "gpt-4o",
        }
        try:
            for future in as_completed(futures, timeout=45):
                model_name = futures[future]
                try:
                    guesses = future.result(timeout=5)
                    all_guesses[model_name] = guesses
                    print(f"[captcha] {model_name}: {guesses}")
                except Exception as e:
                    print(f"[captcha] {model_name} failed: {e}")
                    all_guesses[model_name] = []
        except TimeoutError:
            for f, name in futures.items():
                if name not in all_guesses:
                    print(f"[captcha] {name} timed out")
                    all_guesses[name] = []

    ranked = _vote_on_guesses(all_guesses, captcha_length=captcha_length)
    print(f"[captcha] Ensemble ranked (top 10): {ranked[:10]}")
    print(f"[captcha] Total candidates (incl. confusion variants): {len(ranked)}")
    return ranked if ranked else [""]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def solve_captcha(
    image_b64: str, captcha_length: int = 6, captcha_type_hint: str = ""
) -> list[str]:
    """Solve a captcha image. Returns ranked candidate solutions.

    Automatically detects captcha type (text vs math) and routes to
    the appropriate solver.

    Supported captcha_type_hint values:
        - "text": distorted alphanumeric characters
        - "math": arithmetic expressions
        - "recaptcha_v2", "hcaptcha": external service (handled by runner)

    Args:
        image_b64: Base64-encoded PNG of the captcha image.
        captcha_length: Expected character count for text captchas.
        captcha_type_hint: Optional hint to skip auto-detection.
            Accepted values: "text", "math", "recaptcha_v2", "hcaptcha".

    Returns:
        List of candidate solutions, best guess first.
    """
    # reCAPTCHA/hCaptcha require an external service — out of scope here
    if captcha_type_hint in ("recaptcha_v2", "hcaptcha"):
        print(f"[captcha] {captcha_type_hint} is handled externally by runner")
        return []

    if captcha_type_hint in ("math", "text"):
        captcha_type = captcha_type_hint
        print(f"[captcha] Using config hint: {captcha_type}")
    else:
        captcha_type = detect_captcha_type(image_b64)
        print(f"[captcha] Detected type: {captcha_type}")

    if captcha_type == "math":
        return _solve_math_captcha(image_b64)

    return _solve_text_captcha(image_b64, captcha_length=captcha_length)
