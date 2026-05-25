"""Configuration for captcha_solver — reads all settings from environment variables.

Copy .env.example → .env, fill in your values, then::

    from dotenv import load_dotenv
    load_dotenv()

Or export the variables directly in your shell before running.
"""
from __future__ import annotations

import os

from langchain_openai import AzureChatOpenAI

# ---------------------------------------------------------------------------
# Azure OpenAI shared key
# Used by all three API-backed models.
# ---------------------------------------------------------------------------
AZURE_OPENAI_API_KEY: str = os.environ["AZURE_OPENAI_API_KEY"]

# ---------------------------------------------------------------------------
# Kimi-K2.6  (raw openai client, OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------
AZURE_AI_SERVICES_ENDPOINT: str = os.environ["AZURE_AI_SERVICES_ENDPOINT"]
# e.g. "https://<your-resource>.services.ai.azure.com"

KIMI_DEPLOYMENT: str = os.environ.get("KIMI_DEPLOYMENT", "Kimi-K2-Instruct")

# ---------------------------------------------------------------------------
# Claude Opus 4.6  (Anthropic Foundry on Azure, raw httpx)
# ---------------------------------------------------------------------------
ANTHROPIC_FOUNDRY_BASE_URL: str = os.environ["ANTHROPIC_FOUNDRY_BASE_URL"]
# e.g. "https://<your-resource>.services.ai.azure.com/models/claude-opus-4-6"

AZURE_DEPLOYMENT_CLAUDE: str = os.environ.get(
    "AZURE_DEPLOYMENT_CLAUDE", "claude-opus-4-6"
)

# ---------------------------------------------------------------------------
# GPT-4o  (LangChain AzureChatOpenAI)
# ---------------------------------------------------------------------------
AZURE_OPENAI_ENDPOINT: str = os.environ["AZURE_OPENAI_ENDPOINT"]
# e.g. "https://<your-resource>.openai.azure.com"

AZURE_GPT4O_DEPLOYMENT: str = os.environ.get("AZURE_GPT4O_DEPLOYMENT", "gpt-4o")

OPENAI_API_VERSION: str = os.environ.get("OPENAI_API_VERSION", "2024-02-01")

# ---------------------------------------------------------------------------
# Optional: custom SSL certificate bundle
# Set to the path of a .pem file if you're behind a corporate proxy / Zscaler.
# Leave blank to use the system default.
# ---------------------------------------------------------------------------
SSL_CERT_PATH: str = os.environ.get("SSL_CERT_PATH", "")


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def get_vision_model() -> AzureChatOpenAI:
    """Return an AzureChatOpenAI instance configured for GPT-4o vision."""
    return AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        azure_deployment=AZURE_GPT4O_DEPLOYMENT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=OPENAI_API_VERSION,
        temperature=0,
        max_tokens=256,
    )
