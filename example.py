"""
captcha-solver demo
====================
Reads a captcha image from disk, runs the ensemble solver,
and prints the ranked candidate list.

Usage
-----
    python example.py path/to/captcha.png [--length 6] [--type text|math]

Requirements
------------
    pip install -r requirements.txt
    cp .env.example .env   # then fill in your Azure credentials
"""
from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path


def load_image_b64(path: str) -> str:
    """Read an image file from disk and return it as a base64 string."""
    data = Path(path).read_bytes()
    return base64.b64encode(data).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the captcha-solver ensemble on an image.")
    parser.add_argument("image", help="Path to the captcha image (PNG, JPEG, …)")
    parser.add_argument(
        "--length",
        type=int,
        default=6,
        help="Expected number of characters for text captchas (default: 6)",
    )
    parser.add_argument(
        "--type",
        choices=["text", "math", "auto"],
        default="auto",
        help="Captcha type hint — skips auto-detection when set (default: auto)",
    )
    args = parser.parse_args()

    # Load environment variables from .env (if present)
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        print("(python-dotenv not installed — reading env vars from shell)")

    # Import after load_dotenv so config picks up the variables
    try:
        from captcha_solver import solve_captcha
    except KeyError as exc:
        print(f"\n[error] Missing environment variable: {exc}")
        print("        Copy .env.example → .env and fill in your Azure credentials.\n")
        sys.exit(1)

    # Read image
    try:
        image_b64 = load_image_b64(args.image)
    except FileNotFoundError:
        print(f"[error] File not found: {args.image}")
        sys.exit(1)

    type_hint = "" if args.type == "auto" else args.type

    print(f"\n{'─' * 50}")
    print(f"  Image   : {args.image}")
    print(f"  Length  : {args.length}")
    print(f"  Type    : {args.type}")
    print(f"{'─' * 50}\n")

    start = time.perf_counter()
    guesses = solve_captcha(image_b64, captcha_length=args.length, captcha_type_hint=type_hint)
    elapsed = time.perf_counter() - start

    print(f"\n{'─' * 50}")
    print(f"  Elapsed : {elapsed:.2f}s")
    print(f"  Top answer : {guesses[0] if guesses else '(none)'}")
    print(f"  All candidates (top 10): {guesses[:10]}")
    print(f"{'─' * 50}\n")


if __name__ == "__main__":
    main()
