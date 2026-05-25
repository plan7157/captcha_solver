"""Standalone captcha solver module.
Resolves image-based captchas (text + math) using a 4-model AI ensemble.
Takes a base64 image, returns the answer. Nothing else.

Usage::
    from captcha_solver import solve_captcha, solve_captcha_image
    guesses = solve_captcha(image_b64)
    result = solve_captcha_image(image_b64)
    if result.solved:
        print(result.solution)
"""
from captcha_solver.models import CaptchaResult
from captcha_solver.orchestrator import solve_captcha_image
from captcha_solver.solver import solve_captcha

__all__ = ["CaptchaResult", "solve_captcha", "solve_captcha_image"]
