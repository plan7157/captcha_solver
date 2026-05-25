from __future__ import annotations

from captcha_solver.models import CaptchaResult
from captcha_solver.solver import solve_captcha


def solve_captcha_image(image_b64: str, captcha_length: int = 6) -> CaptchaResult:
    """Solve a captcha from a base64-encoded image."""
    try:
        guesses = solve_captcha(image_b64, captcha_length=captcha_length)
        if not guesses or not guesses[0]:
            return CaptchaResult(solved=False, error="No valid guesses produced")
        return CaptchaResult(solved=True, solution=guesses[0], guesses=guesses)
    except Exception as e:
        return CaptchaResult(solved=False, error=f"Captcha solver error: {e}")
