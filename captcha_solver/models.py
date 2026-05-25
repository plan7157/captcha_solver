"""Data models for the captcha solver module.

Success-rate note
-----------------
The AI ensemble achieves ~20% per-attempt accuracy on typical
distorted-text captchas. With n retries the cumulative probability
of at least one success is:

    P(success) = 1 - (1 - 0.20)^n

Key thresholds:
    n =  3 →  49%
    n = 10 →  89%
    n = 15 →  96%
    n = 21 →  99%  ← recommended

The caller should retry up to 21 times to reach >=99% cumulative success.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CaptchaResult:
    """Result of solving a captcha image.

    solved=True means the AI produced guesses (not that they're correct).
    The caller must verify by filling/submitting and checking the page.
    """

    solved: bool
    solution: str = ""
    guesses: list = field(default_factory=list)
    captcha_type: str = "text"
    error: str | None = None
