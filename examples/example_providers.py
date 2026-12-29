"""Model provider configuration — explained without any network access.

This example never calls a provider. It shows the configuration contract
(the environment variables, the no-default-model rule, the budget check) and
what each failure mode looks like, using the offline NullProvider and a
mock-configured OpenAICompatibleProvider that refuses before connecting.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training_data_bot.core.exceptions import ConfigurationError
from training_data_bot.core.resilience import UsageBudget
from training_data_bot.generation.providers import (
    GenerationRequest,
    NullProvider,
    OpenAICompatibleProvider,
)


def main() -> None:
    print("The core pipeline is deterministic and offline — it never calls a model.")
    print("Real generation is opt-in and configured entirely by environment:\n")
    print("  TRAINING_DATA_BOT_API_BASE   e.g. https://router.huggingface.co/v1 (or any OpenAI-compatible endpoint)")
    print("  TRAINING_DATA_BOT_API_KEY    or OPENAI_API_KEY / HUGGING_FACE_HUB_TOKEN")
    print("  TRAINING_DATA_BOT_MODEL      REQUIRED — there is deliberately no default model\n")

    print("1) Calling the deterministic engine's placeholder fails loudly:")
    try:
        NullProvider().complete(GenerationRequest(prompt="hi"))
    except ConfigurationError as error:
        print(f"   ConfigurationError: {error}\n")

    print("2) Half-configured providers refuse to construct:")
    os.environ["TRAINING_DATA_BOT_API_BASE"] = "http://localhost:9/v1"
    os.environ.pop("TRAINING_DATA_BOT_MODEL", None)
    try:
        OpenAICompatibleProvider()
    except ConfigurationError as error:
        print(f"   ConfigurationError: {error}\n")

    print("3) A fully-configured provider checks its budget BEFORE any request:")
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:9/v1", api_key="demo-key", model="demo-model",
        budget=UsageBudget(max_calls=0),
    )
    try:
        provider.complete(GenerationRequest(prompt="hi"))
    except Exception as error:
        print(f"   {type(error).__name__}: {error}")
        print("   (nothing was sent — the refusal happens before the socket opens)\n")

    print("See tests/test_providers.py for the full contract: retries on 429/5xx,")
    print("typed auth errors, malformed-response handling, and the on-the-wire shape.")


if __name__ == "__main__":
    main()
