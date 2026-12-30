# llm-client

One `complete()` for OpenAI, Anthropic, Gemini, Groq, Mistral, Together and
Ollama. Retry, an optional cache and a single family of exceptions come with it.

```python
from llm_client import LLMClient

client = LLMClient("anthropic", "claude-sonnet-5")
result = client.complete("Name three prime numbers.", system="Answer tersely.")

result.text                  # the answer, a str
result.usage.total_tokens    # an int, or None if the vendor did not say
result.raw                   # the untouched SDK response
```

Change the provider and the model, and the rest of your code stays put. SDK imports, request shapes,
token field names and the HTTP codes worth retrying all stay behind the call.

It works offline too, for tests:

```python
>>> LLMClient("mock").complete("hi").text
'Mock response for prompt (2 characters)'
```

## Install

```bash
pip install "llm-client[anthropic] @ git+https://github.com/gr8monk3ys/llm-client@v0.1.2"
```

Python 3.11 or newer. Take only the extras you use: `[openai]` (also covers Groq,
Mistral and Together), `[anthropic]`, `[gemini]` or `[all]`. Ollama and the mock
need none.

> [!WARNING]
> `pip install llm-client` installs an unrelated package that owns the name on
> PyPI. Install from git, as above.

## What it retries

Only failures known to be transient. A bad key fails the same way every time, and
retrying a `KeyError` four times turns one clear failure into a slow one. An
exception with no HTTP status is a bug, here or in an SDK, so it is raised at
once.

| Exception | Raised for | Retried |
|---|---|---|
| `LLMRateLimitError` | 429 | yes |
| `LLMServerError` | 5xx, including Anthropic's 529 | yes |
| `LLMTimeoutError` | the request timed out | yes |
| `LLMConnectionError` | the provider could not be reached | yes |
| `LLMClientError` | 400, 401, 403, 404, 405, 422, and an Anthropic refusal | no |
| `LLMConfigurationError` | unknown provider, missing key, missing SDK | no |

All of them subclass `LLMError`, so you never import a vendor SDK to catch
something. Anything else arrives as a plain `LLMProviderError` and is retried only
if it carries a 5xx. A refusal is worth a note: Anthropic returns it as a 200 with no
usable text. Here it raises.

Backoff is exponential with jitter, three retries by default. The OpenAI
and Anthropic SDKs are built with their own retries off, so the two policies
cannot multiply.

## Providers

| `provider` | Extra | API key | Default model |
|---|---|---|---|
| `openai` | `[openai]` | `OPENAI_API_KEY` | `gpt-4o` |
| `anthropic` | `[anthropic]` | `ANTHROPIC_API_KEY` | `claude-sonnet-5` |
| `gemini` | `[gemini]` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini-1.5-pro` |
| `groq` | `[openai]` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| `mistral` | `[openai]` | `MISTRAL_API_KEY` | `mistral-large-latest` |
| `together` | `[openai]` | `TOGETHER_API_KEY` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |
| `ollama` | none | none | `llama3.2` |
| `mock` | none | none | `mock-model` |

Pass a model. Apart from Anthropic's, the defaults came with the projects this
was extracted from and may be behind the vendor's current line.

`LLMClient()` with no arguments reads the environment, so a deployment can change
model without a code change. The provider comes from `LLM_PROVIDER`, else
`openai`. The model comes from `<PROVIDER>_MODEL`, then `LLM_MODEL`, then the
default.

## More of the interface

```python
# A message list works wherever a bare prompt does.
client.complete(
    [{"role": "user", "content": "Give me a JSON object with one key, 'ok'."}],
    json_mode=True,
    max_tokens=64,
)

# The same call, async.
await client.acomplete("Name three primes.")

# A cache, off by default.
LLMClient("anthropic", cache=True, cache_ttl=600)
```

<details>
<summary>Cache</summary>

In memory, with a TTL, one per client instance. Two clients never share entries.
The key covers provider, model, messages, system prompt and every request
parameter. `cache_ttl` defaults to one hour and `cache_maxsize` to 100.

A hit returns a `Completion` with empty `usage` and `raw=None`, because nothing
was billed for it. `cache_stats()` and `clear_cache()` do what they say.

</details>

<details>
<summary>JSON mode</summary>

`json_mode=True` asks for JSON natively where the provider can:
`response_format` on the OpenAI-compatible ones, `response_mime_type` on Gemini,
`format` on Ollama. Anthropic has no such flag, so an instruction is added to the
system prompt. The result is not parsed or validated.

</details>

<details>
<summary><code>temperature</code> on Anthropic</summary>

Sampling was removed from particular models, not from the Messages API. Fable 5,
Mythos 5, Opus 5, Opus 4.8, Opus 4.7 and Sonnet 5 reject `temperature` with an
HTTP 400, so it is dropped and a `UserWarning` is raised once per client. Opus
4.6, Sonnet 4.6, Sonnet 4.5, Haiku 4.5 and older still honour it, and it is
forwarded through `extra_body`, because the SDK took it out of
`messages.create()`.

`anthropic_accepts_sampling(model)` answers the question directly, and
`SAMPLING_REMOVED_PREFIXES` is the list. `ANTHROPIC_MOST_CAPABLE_MODEL`
(`claude-fable-5`) names the model to use when capability matters more than cost.
Every other provider takes `temperature` as normal.

</details>

<details>
<summary>Endpoints and tuning</summary>

| Provider | Endpoint |
|---|---|
| `groq` | `https://api.groq.com/openai/v1` |
| `mistral` | `https://api.mistral.ai/v1` |
| `together` | `https://api.together.xyz/v1` |
| `ollama` | `OLLAMA_BASE_URL`, default `http://localhost:11434` |

Groq, Mistral and Together speak the OpenAI chat-completions protocol, so they
share one adapter. `base_url=` overrides any of them.

`timeout` defaults to 60 seconds. The Gemini adapter does not pass `timeout` or
`base_url` on to its SDK. `max_retries`, `retry_initial_delay`,
`retry_max_delay` and `retry_exp_base` shape the backoff.

`google`, `claude` and `gpt` work as aliases for `gemini`, `anthropic` and
`openai`.

</details>

## What it leaves out

Streaming, tool calls, images and embeddings. If you need one of those, use the
vendor's SDK.

## Development

```bash
uv sync --group dev
make check
```

The tests put fake SDK modules in `sys.modules`, so the suite runs with no
provider installed and no network.

## Licence

[MIT](LICENSE). Made by [Lorenzo Scaturchio](https://lscaturchio.xyz).
