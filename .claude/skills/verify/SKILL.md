---
name: verify
description: Installs llm-client and runs one completion through the offline mock provider, proving the public LLMClient.complete() path works end to end.
---

# Verify llm-client

This is a library, so there is no server to boot. The `mock` provider needs no SDK, key or network.

1. Install (dev group, from the lockfile):

   ```bash
   uv sync --frozen
   ```

2. Run one completion through the public interface:

   ```bash
   uv run python -c 'from llm_client import LLMClient; r = LLMClient("mock").complete("ping"); print(r.provider, r.model, repr(r.text))'
   ```

   Expected output, exactly:

   ```
   mock mock-model 'Mock response for prompt (4 characters)'
   ```

3. Nothing to stop: the command exits on its own.

A real provider (`openai`, `anthropic`, `gemini`, ...) needs its extra installed and its API key in the environment; see the provider table in `README.md`. Do not use one for verification.
