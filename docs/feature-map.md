# Feature map

`llm-client` is a library with no CLI, so each row is a public entry point
exported from `llm_client`. Every "How to check" command was run against the
`mock` provider (offline, no key) from the repo root.

| Feature | Where | How to reach it | How to check it works |
|---|---|---|---|
| Complete a prompt | `LLMClient.complete` in `src/llm_client/client.py` | `LLMClient("mock").complete("hi", system="s")` | `uv run python -c "from llm_client import LLMClient; print(LLMClient('mock').complete('hi').text)"` prints `Mock response for prompt (2 characters)` |
| Complete a message list | `LLMClient.complete` | pass `[{"role": "user", "content": "hi"}]` instead of a string | same output as a bare prompt |
| Ask for JSON | `json_mode=True` on `complete` | `client.complete("hi", json_mode=True)` | returns a `Completion`; the text is not parsed or validated |
| Async completion | `LLMClient.acomplete` | `await client.acomplete("hi")` | `asyncio.run(LLMClient('mock').acomplete('hi'))` returns a `Completion` |
| Pick provider and model from the environment | `LLMClient()` with no arguments | `LLM_PROVIDER=mock LLM_MODEL=m1` | `LLMClient().provider, .model` give `mock`, `m1` |
| Choose a provider | `PROVIDERS`, `get_provider_class` | `LLMClient("openai" \| "anthropic" \| "gemini" \| "groq" \| "mistral" \| "together" \| "ollama" \| "mock")` | `get_provider_class("google")` returns the Gemini class; `LLMClient("nope")` raises `LLMConfigurationError` listing the choices |
| See which providers are usable | `available_providers`, `provider_available` | `provider_available("mock")` | prints `True`; `available_providers()` is `[]` with no keys or SDKs, and never lists `mock` |
| Retry transient failures | `max_retries`, `retry_*` arguments; `build_retry` in `src/llm_client/retry.py` | `LLMClient(..., max_retries=5)` | `uv run pytest tests/test_retry.py -q` |
| Tell transient from permanent errors | `LLMError` hierarchy, `is_retryable` | `is_retryable(LLMRateLimitError("x"))` | `True`; `is_retryable(LLMClientError("x"))` is `False` |
| Response cache | `ResponseCache`; `cache=True`, `cache_ttl`, `cache_maxsize` | `LLMClient("mock", cache=True)` | `cache_enabled` is `True`; `cache_stats()` shows `current_size`; `clear_cache()` empties it |
| Anthropic sampling guard | `anthropic_accepts_sampling`, `SAMPLING_REMOVED_PREFIXES`, `ANTHROPIC_MOST_CAPABLE_MODEL` | `anthropic_accepts_sampling("claude-sonnet-5")` | `False`; `"claude-sonnet-4-5"` gives `True` |
| Result types | `Completion`, `Usage`, `Message` in `src/llm_client/types.py` | the return value of `complete` | `result.text`, `.provider`, `.model`, `.usage.total_tokens` |

The whole surface is also exercised offline by `./scripts/verify`.
