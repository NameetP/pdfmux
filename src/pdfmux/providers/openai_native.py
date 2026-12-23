"""OpenAI native provider — GPT-6 Luna (default) / GPT-4o family for vision extraction.

gpt-4o and gpt-4o-mini are retired from the OpenAI API on 2027-01-14
(https://developers.openai.com/api/docs/deprecations). gpt-6-luna is OpenAI's
recommended successor and is now the default; gpt-4o / gpt-4o-mini stay listed
and usable (via explicit `model=`) until their shutdown date — removing them
early would break callers pinning them. See NameetP/pdfmux#67.
"""

from __future__ import annotations

import base64
import os

from pdfmux.providers.base import CostEstimate, LLMProvider, ModelInfo
from pdfmux.retry import with_retry


class OpenAINativeProvider(LLMProvider):
    name = "openai"
    default_model = "gpt-6-luna"

    def sdk_installed(self) -> bool:
        try:
            import openai  # noqa: F401

            return True
        except ImportError:
            return False

    def has_credentials(self) -> bool:
        return bool(os.environ.get("OPENAI_API_KEY"))

    def available(self) -> bool:
        return self.sdk_installed() and self.has_credentials()

    def supported_models(self) -> list[ModelInfo]:
        # Pricing per MTok, verified 2026-12-23 against developers.openai.com/api/docs/pricing
        # (gpt-6-luna, Standard tier) and developers.openai.com/api/docs/deprecations
        # (gpt-4o / gpt-4o-mini retirement 2027-01-14, successor = gpt-6-luna). See #67.
        return [
            ModelInfo(
                id="gpt-6-luna",
                capabilities=("ocr", "tables", "structured", "charts"),
                input_cost_per_mtok=0.10,
                output_cost_per_mtok=0.50,
            ),
            ModelInfo(
                id="gpt-4o",
                capabilities=("ocr", "tables", "structured", "charts"),
                input_cost_per_mtok=2.50,
                output_cost_per_mtok=10.0,
            ),
            ModelInfo(
                id="gpt-4o-mini",
                capabilities=("ocr", "tables", "structured"),
                input_cost_per_mtok=0.15,
                output_cost_per_mtok=0.60,
            ),
        ]

    def estimate_cost(self, image_bytes_count: int, prompt_tokens: int = 200) -> CostEstimate:
        # Dollar rates: gpt-6-luna Standard tier, verified 2026-12-23 against
        # developers.openai.com/api/docs/pricing ($0.10/$0.50 per MTok in/out).
        #
        # TODO(#67): the 765-tokens-per-image figure below is gpt-4o's tile-based
        # vision tokenization (85 base + 170/512px tile) carried over from before
        # this fix. gpt-6-luna uses a different patch-based scheme (~1.2 tokens per
        # 32px patch, capped at 2500 patches in high detail), so the *token count*
        # is not yet recalibrated for pdfmux's actual page-render resolution — only
        # the $/MTok rate has been verified. Recalibrate against a live gpt-6-luna
        # call before trusting this estimate for budgeting.
        input_tokens = 765 + prompt_tokens
        output_tokens = 500
        cost = (input_tokens * 0.10 + output_tokens * 0.50) / 1_000_000
        return CostEstimate(input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost)

    @with_retry(max_attempts=3, backoff_base=2.0)
    def extract_page(self, image_bytes: bytes, prompt: str, model: str | None = None) -> str:
        import openai

        client = openai.OpenAI()
        image_b64 = base64.b64encode(image_bytes).decode()

        response = client.chat.completions.create(
            model=model or self.default_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}",
                                "detail": "high",
                            },
                        },
                    ],
                }
            ],
            max_tokens=4096,
        )
        return response.choices[0].message.content or ""
