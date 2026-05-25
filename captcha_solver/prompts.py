"""Prompts and character confusion map for the captcha solver."""

# ---------------------------------------------------------------------------
# Text captcha prompts
# ---------------------------------------------------------------------------

TEXT_CAPTCHA_PROMPT = (
    "This image contains a distorted text captcha with exactly {captcha_length} characters. "
    "The characters are uppercase letters (A-Z) and/or digits (0-9). "
    "Look carefully at each character — they may be warped, noisy, or overlapping. "
    "Reply with ONLY the {captcha_length}-character answer, nothing else. "
    "Do not include spaces, punctuation, or explanations."
)

# Ultra-concise version for Kimi-K2.6: long prompts cause the model to exhaust
# max_tokens on reasoning (thinking) before producing any visible content.
KIMI_TEXT_CAPTCHA_PROMPT = (
    "Read the captcha text. Reply with ONLY the characters, uppercase, no spaces."
)

# ---------------------------------------------------------------------------
# Math captcha prompts
# ---------------------------------------------------------------------------

MATH_CAPTCHA_PROMPT = (
    "This image contains a math captcha showing an arithmetic expression "
    "(e.g. '3 + 7', '12 × 4', '15 ÷ 3'). "
    "Solve the expression and reply with ONLY the numeric answer, nothing else."
)

KIMI_MATH_CAPTCHA_PROMPT = (
    "Solve the math expression in this image. Reply with ONLY the numeric answer."
)

# ---------------------------------------------------------------------------
# Classification prompt
# ---------------------------------------------------------------------------

CLASSIFY_PROMPT = (
    "Look at this captcha image. Does it contain a math expression "
    "(addition, subtraction, multiplication, or division of numbers) "
    "or distorted text/letters? "
    "Reply with exactly one word: MATH or TEXT."
)

# ---------------------------------------------------------------------------
# Character confusion map
# ---------------------------------------------------------------------------

CONFUSION_MAP: dict[str, list[str]] = {
    "S": ["5"],
    "5": ["S"],
    "Z": ["2"],
    "2": ["Z"],
    "8": ["B", "3"],
    "B": ["8", "R", "F"],
    "3": ["8"],
    "4": ["A"],
    "A": ["4", "G", "K"],
    "K": ["A"],
    "U": ["I", "V"],
    "I": ["1", "U"],
    "1": ["I"],
    "P": ["D"],
    "D": ["P"],
    "0": ["O", "8"],
    "O": ["0"],
    "R": ["B"],
    "G": ["Q", "6", "A"],
    "Q": ["G"],
    "T": ["J"],
    "J": ["T"],
    "F": ["B"],
    "W": ["Y"],
    "Y": ["W"],
}
