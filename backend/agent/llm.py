"""Provider-agnostic cloud LLM adapter (Anthropic Claude, OpenAI, Google Gemini) with cost tracking."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

from backend.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResponse:
    provider: str
    model: str
    raw_text: str
    parsed: dict[str, Any]
    input_tokens: int
    output_tokens: int
    estimated_usd: float
    latency_s: float


def _extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from raw LLM output (handling markdown code fences)."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class LLMClient:
    """Thin provider-agnostic client supporting Anthropic, OpenAI, and Google Gemini."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = (provider or self.settings.llm_provider).lower()
        self.model = model or self.settings.llm_model

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.4,
        max_tokens: int = 4096,
    ) -> tuple[T, LLMResponse]:
        """Call the configured provider, parse JSON, and validate against `schema`."""
        t0 = time.monotonic()
        if self.provider == "anthropic":
            raw, in_tok, out_tok = self._call_anthropic(system_prompt, user_prompt, temperature, max_tokens)
        elif self.provider == "openai":
            raw, in_tok, out_tok = self._call_openai(system_prompt, user_prompt, temperature, max_tokens)
        elif self.provider == "gemini":
            raw, in_tok, out_tok = self._call_gemini(system_prompt, user_prompt, temperature, max_tokens)
        else:
            raise ValueError(f"Unsupported LLM provider '{self.provider}'. Use anthropic, openai, or gemini.")

        latency = round(time.monotonic() - t0, 3)
        parsed = _extract_json_object(raw)
        validated = schema.model_validate(parsed)
        cost = self.settings.estimate_llm_cost_usd(self.model, in_tok, out_tok)

        resp = LLMResponse(
            provider=self.provider,
            model=self.model,
            raw_text=raw,
            parsed=validated.model_dump(),
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_usd=cost,
            latency_s=latency,
        )
        return validated, resp

    def _call_anthropic(
        self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int
    ) -> tuple[str, int, int]:
        if not self.settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set in .env")
        import anthropic  # type: ignore[import-not-found]

        client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(block.text for block in msg.content if hasattr(block, "text"))
        in_tok = int(getattr(msg.usage, "input_tokens", 0))
        out_tok = int(getattr(msg.usage, "output_tokens", 0))
        return text, in_tok, out_tok

    def _call_openai(
        self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int
    ) -> tuple[str, int, int]:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in .env")
        import openai  # type: ignore[import-not-found]

        client = openai.OpenAI(api_key=self.settings.openai_api_key)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = resp.choices[0].message.content or "{}"
        in_tok = int(getattr(resp.usage, "prompt_tokens", 0))
        out_tok = int(getattr(resp.usage, "completion_tokens", 0))
        return text, in_tok, out_tok

    def _call_gemini(
        self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int
    ) -> tuple[str, int, int]:
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        from google import genai  # type: ignore[import-not-found]
        from google.genai import types  # type: ignore[import-not-found]

        client = genai.Client(api_key=self.settings.gemini_api_key)
        resp = client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
                response_mime_type="application/json",
            ),
        )
        text = resp.text or "{}"
        meta = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        return text, in_tok, out_tok
