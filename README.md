# captcha-solver

![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python)
![License](https://img.shields.io/badge/license-MIT-green)
![Models](https://img.shields.io/badge/models-4%20ensemble-purple)
![Azure](https://img.shields.io/badge/Azure-OpenAI%20%7C%20Foundry-0078D4?logo=microsoftazure)

> A production-grade captcha solver built on a **4-model AI ensemble** — combining local OCR with three cloud vision models (Kimi-K2.6, Claude Opus 4.6, GPT-4o) running in parallel, fused via Needleman-Wunsch sequence alignment and majority voting.

---

## Why this project

Distorted-text captchas are deliberately adversarial: no single model is reliable enough on its own. This module takes the approach used in competitive OCR benchmarks — run multiple independent models, align their outputs character by character, and vote. The result is a system that is more accurate and more robust to any single model's failure mode.

The design also reflects real production constraints: the models must run in parallel (latency), handle transient API errors gracefully (retry with backoff), and degrade cleanly when one model times out or fails.

---

## Architecture

```
solve_captcha(image_b64)
        │
        ▼
detect_captcha_type()
   ├─ ddddocr OCR → regex heuristic (fast, no API call)
   └─ GPT-4o fallback if heuristic is ambiguous
        │
   ┌────┴────────────────────────────┐
   ▼                                 ▼
_solve_text_captcha()        _solve_math_captcha()
   │                                 │
   ├─ ddddocr (local)                ├─ ddddocr → safe_eval_math
   │                                 │
   └─ ThreadPoolExecutor (3 workers) └─ ThreadPoolExecutor (3 workers)
       ├─ Kimi-K2.6  ──────────────────── Kimi-K2.6
       ├─ Claude Opus 4.6 ──────────────── Claude Opus 4.6
       └─ GPT-4o ───────────────────────── GPT-4o
               │                                   │
               ▼                                   ▼
    _vote_on_guesses()               Counter → most_common()
       ├─ confusion-map expansion
       ├─ Needleman-Wunsch alignment
       └─ majority vote per column
               │
               ▼
       ranked candidate list
       (best guess first)
```

---

## Technical highlights

### Multi-model ensemble with parallel inference
All three cloud models are dispatched simultaneously via `ThreadPoolExecutor`. The module never waits for them serially — the wall-clock time equals the slowest model, not their sum.

### Needleman-Wunsch alignment for OCR voting
Rather than a simple string match, guesses from different models are globally aligned using the Needleman-Wunsch algorithm (the same algorithm used in bioinformatics for DNA sequence alignment). This handles the common case where one model reads 5 characters and another reads 6 — they are aligned column by column before voting, so a single insertion error doesn't corrupt the entire vote.

### Confusion-map expansion
After voting, the best guess is expanded with a curated confusion map of visually similar characters (S↔5, Z↔2, B↔8, 0↔O, …). This dramatically increases the candidate pool without additional API calls, which matters when the module is used in a retry loop.

### Raw `openai` client for Kimi — not LangChain
Kimi-K2.6 is a reasoning model: it spends tokens on internal `reasoning_content` before producing visible output. LangChain's `ChatOpenAI.invoke()` adds ~20× overhead inside `ThreadPoolExecutor` due to event-loop conflicts. The raw `openai` client eliminates that overhead. The module also implements a fallback: if `finish_reason == "length"` (reasoning exhausted `max_tokens`), it extracts the answer directly from `reasoning_content` via regex rather than returning empty.

### Raw `httpx` for Claude — not LangChain
Claude is accessed via the Anthropic Foundry endpoint on Azure, which uses the Anthropic Messages API (not the Azure OpenAI format). The raw `httpx` call with manual retry logic gives full control over rate-limit handling (`retry-after` header), exponential backoff, and SSL certificate configuration — all of which matter in corporate environments.

### Safe math evaluation — no `eval()`
Math captchas are solved by first passing OCR text through a regex (`\d+\s*[op]\s*\d+`), then dispatching to a whitelisted operator map (`operator.add`, `operator.mul`, …). There is no `eval()` call anywhere in the codebase.

---

## Models & integrations

| Model | Provider | Client | Use case |
|---|---|---|---|
| **ddddocr** | Local (no API) | Python lib | Fast first pass, type detection |
| **Kimi-K2.6** | Azure AI Services | Raw `openai` client | Reasoning-capable OCR |
| **Claude Opus 4.6** | Anthropic Foundry on Azure | Raw `httpx` | High-accuracy vision |
| **GPT-4o** | Azure OpenAI | LangChain `AzureChatOpenAI` | Broad vision model, type classification |

---

## Expected accuracy

Each attempt has ~20% individual success rate on heavily distorted captchas. The retry strategy reaches:

| Attempts | Cumulative success |
|---|---|
| 3 | ~49% |
| 10 | ~89% |
| 15 | ~96% |
| **21** | **~99%** ← recommended |

---

## Project structure

```
captcha_solver/
├── __init__.py       # Public API
├── config.py         # All credentials read from environment variables
├── models.py         # CaptchaResult dataclass
├── orchestrator.py   # Thin wrapper returning structured CaptchaResult
├── prompts.py        # Prompt strings + CONFUSION_MAP
└── solver.py         # Full ensemble engine (~840 lines)

example.py            # Runnable demo
requirements.txt
.env.example
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/captcha-solver.git
cd captcha-solver
pip install -r requirements.txt
```

### 2. Configure credentials

```bash
cp .env.example .env
# Edit .env — fill in your Azure endpoints and API key
```

You need Azure deployments for:
- **GPT-4o** (Azure OpenAI)
- **Claude Opus 4.6** (Anthropic Foundry on Azure)
- **Kimi-K2.6** (Azure AI Services, OpenAI-compatible endpoint)

### 3. Run the demo

```bash
python example.py path/to/captcha.png
```

---

## Usage

```python
from dotenv import load_dotenv
load_dotenv()

from captcha_solver import solve_captcha, solve_captcha_image

# Returns a ranked list — best guess first
guesses = solve_captcha(image_b64, captcha_length=6)
print(guesses[0])

# Structured result object
result = solve_captcha_image(image_b64)
if result.solved:
    print(result.solution)

# Skip auto-detection with a type hint
guesses = solve_captcha(image_b64, captcha_type_hint="math")
guesses = solve_captcha(image_b64, captcha_type_hint="text", captcha_length=6)
```

### Recommended retry loop

```python
for attempt in range(21):
    guesses = solve_captcha(image_b64)
    if submit_captcha_and_verify(guesses[0]):
        print(f"Solved on attempt {attempt + 1}")
        break
```

---

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `AZURE_OPENAI_API_KEY` | ✅ | — | Shared API key for all Azure models |
| `AZURE_AI_SERVICES_ENDPOINT` | ✅ | — | Kimi base URL (Azure AI Services) |
| `KIMI_DEPLOYMENT` | — | `Kimi-K2-Instruct` | Kimi deployment name |
| `ANTHROPIC_FOUNDRY_BASE_URL` | ✅ | — | Claude base URL (Anthropic Foundry) |
| `AZURE_DEPLOYMENT_CLAUDE` | — | `claude-opus-4-6` | Claude deployment name |
| `AZURE_OPENAI_ENDPOINT` | ✅ | — | GPT-4o Azure OpenAI endpoint |
| `AZURE_GPT4O_DEPLOYMENT` | — | `gpt-4o` | GPT-4o deployment name |
| `OPENAI_API_VERSION` | — | `2024-02-01` | Azure OpenAI API version |
| `SSL_CERT_PATH` | — | — | Custom `.pem` bundle for corporate proxies |

---

## Skills demonstrated

- **Multi-model AI orchestration** — designing an ensemble where models complement each other's weaknesses
- **Azure AI integrations** — Azure OpenAI (LangChain), Anthropic Foundry (raw httpx), Azure AI Services (raw openai client)
- **Parallel inference** — `ThreadPoolExecutor` with `as_completed` and per-future timeout handling
- **Sequence alignment** — Needleman-Wunsch for character-level cross-model voting
- **Production reliability** — exponential backoff, `retry-after` header parsing, SSL configuration, graceful timeout degradation
- **LLM-specific engineering** — reasoning token budget management for Kimi-K2.6, fallback extraction from `reasoning_content`

---

## License

MIT — free to use, modify, and distribute.
