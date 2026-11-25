"""LlamaIndex LLM adapter for the Gemini API (Gemini and Gemma models).

LlamaIndex orchestrates retrieval -> reranking -> prompt -> LLM; this class is the "LLM" it calls.
It routes every call through the project's own Gemini client so the Week 1 lessons still apply:
pinned API version, free-tier pacing, no retries on 4xx, a daily-quota error aborts the batch
(QuotaExhausted), and identical prompts are served from the JSON cache (never paid twice).

Token usage includes *thinking* tokens (billed as output on Gemini 2.5+/3.x models) - the
Week 1-2 runs recorded candidates only, which under-stated cost for thinking models.
Gemma models (open weights, free tier) take no system instruction, so it is prepended to the prompt.
"""
from __future__ import annotations

import re
import time
from typing import Any

from llama_index.core.base.llms.types import CompletionResponse, CompletionResponseGen, LLMMetadata
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_completion_callback
from pydantic import PrivateAttr

from ..llm.cache import JsonCache, cost
from ..llm.gemini_client import QuotaExhausted, classify, make_client, Pacer


def usage_of(resp) -> tuple[int, int, int]:
    """(input, output incl. thinking, thinking) tokens of a Gemini response."""
    um = getattr(resp, "usage_metadata", None)
    i = int(getattr(um, "prompt_token_count", 0) or 0)
    o = int(getattr(um, "candidates_token_count", 0) or 0)
    t = int(getattr(um, "thoughts_token_count", 0) or 0)
    return i, o + t, t


class GeminiLLM(CustomLLM):
    """`CustomLLM` backed by google-genai; works for gemini-* and gemma-* model ids."""

    model: str
    system_prompt: str | None = None
    temperature: float = 0.0
    prompt_version: str = "-"
    max_retries: int = 6
    use_cache: bool = True
    context_window: int = 128_000
    num_output: int = 4_096

    _cache: JsonCache = PrivateAttr()
    _client: Any = PrivateAttr(default=None)
    _last: dict = PrivateAttr(default_factory=dict)       # usage of the latest call (for cost / latency logs)

    def __init__(self, **data):
        super().__init__(**data)
        self._cache = JsonCache()

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name=self.model, context_window=self.context_window, num_output=self.num_output)

    @property
    def is_gemma(self) -> bool:
        return self.model.startswith("gemma")

    def _generate(self, prompt: str):
        from google.genai import types
        if self._client is None:
            self._client = make_client()
        cfg = types.GenerateContentConfig(temperature=self.temperature)
        contents = prompt
        if self.system_prompt:
            if self.is_gemma:                               # no system role on Gemma: prepend instead
                contents = f"{self.system_prompt}\n\n{prompt}"
            else:
                cfg.system_instruction = self.system_prompt
        for attempt in range(self.max_retries):
            Pacer.wait()
            try:
                return self._client.models.generate_content(model=self.model, contents=contents, config=cfg)
            except Exception as e:  # noqa: BLE001
                action, wait = classify(e)
                if action == "abort":
                    raise QuotaExhausted(str(e)[:300]) from e
                if action == "fail" or attempt == self.max_retries - 1:
                    raise
                time.sleep(wait * (attempt + 1))            # 503 'high demand' needs a growing back-off

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        key = JsonCache.key("llm", self.model, self.prompt_version, self.system_prompt or "", prompt)
        if self.use_cache and (hit := self._cache.get(key)):
            self._last = {**hit, "cached": True, "cost_usd": cost(self.model, hit["input_tokens"], hit["output_tokens"])}
            return CompletionResponse(text=hit["text"], raw=self._last)
        t0 = time.perf_counter()
        resp = self._generate(prompt)
        text = resp.text or ""
        if self.is_gemma:                                   # Gemma may echo its reasoning in a 'thought' block
            text = re.sub(r"(?s)^<thought>.*?</thought>\s*", "", text)
        i, o, t = usage_of(resp)
        rec = {"text": text, "latency_s": round(time.perf_counter() - t0, 3), "input_tokens": i,
               "output_tokens": o, "thinking_tokens": t}
        if self.use_cache:
            self._cache.put(key, rec)
        self._last = {**rec, "cached": False, "cost_usd": cost(self.model, i, o)}
        return CompletionResponse(text=text, raw=self._last)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        r = self.complete(prompt, formatted=formatted, **kwargs)
        yield CompletionResponse(text=r.text, delta=r.text, raw=r.raw)

    async def acomplete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        """Run the blocking call in a worker thread so async callers (Ragas) can overlap requests;
        the shared Pacer still spaces request starts for the free-tier rate limit."""
        import asyncio
        return await asyncio.to_thread(self.complete, prompt, formatted, **kwargs)

    async def astream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        r = await self.acomplete(prompt, formatted, **kwargs)

        async def gen():
            yield CompletionResponse(text=r.text, delta=r.text, raw=r.raw)
        return gen()

    @property
    def last(self) -> dict:
        """Usage record of the most recent call: tokens (incl. thinking), latency, cost, cached."""
        return self._last
