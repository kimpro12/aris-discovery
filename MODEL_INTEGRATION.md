# Model integration

| Role | Provider | Model |
| --- | --- | --- |
| Knowledge synthesis and hypothesis generation | Antigravity CLI | `gemini-4-neon-high` |
| Implementation, repair, and profiling decisions | Antigravity CLI | `gemini-4-neon-high` |
| Independent code audits | Fresh Antigravity CLI sessions | `gemini-4-neon-high` |
| Scientific screening and supervision | OpenAI Responses API or manual bridge | `gpt-6.2-sol` |

## Gemini through Antigravity

Install a current Antigravity CLI on the host where you run the harness. Authenticate with an account or supported enterprise setup that has access to Gemini 4 Neon. Confirm that `agy models` lists `gemini-4-neon-high`. Antigravity offers multiple Neon reasoning levels. Set the exact slug supported by your account for each research role.

The adapter starts a native custom agent using `--agent` and pins the configured slug with `--model`. Each call runs a single prompt in a new process and temporary workspace. Auditors receive their assigned focus, a snapshot of the experiment specification and implementation, and the test contract. The adapter leaves workspace customizations and MCP inheritance disabled and uses plan mode. Repository writes and experiment runs go through the harness using the implementation artifact returned by the agent.

The adapter uses headless streaming JSON to carry large source and evidence payloads through stdin. A CLI error or unusable reply surfaces in the campaign. Antigravity’s documented success envelope does not always report the model slug, so the CLI’s explicit model selection is the direct source of enforcement.

[Antigravity headless mode](https://antigravity.google/docs/cli/headless/) · [Model selection](https://antigravity.google/docs/models) · [Custom agents](https://antigravity.google/docs/subagents/) · [Native agent configuration](https://antigravity.google/docs/build-plugins)

## GPT through the OpenAI API

To use GPT automatically, set the supervisor route in your research config and set `OPENAI_API_KEY` outside the config. The API account must have access to `gpt-6.2-sol` and its own API billing.

```yaml
models:
  scientific_supervisor:
    provider: openai
    model: gpt-6.2-sol
    base_url: https://api.openai.com/v1  # optional; or set OPENAI_BASE_URL
    effort: medium
    timeout_seconds: 900
```

The adapter sends the scientific task and its input to the Responses API with `store: false`. Each request starts a fresh context and includes the supplied experiment specifications, scientific policy, budget and raw evidence. It rejects an unsuccessful reply or a response from a model other than the requested model or its dated snapshot.

[GPT-6.2 Sol model card](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create)

## Manual GPT bridge

Use `provider: manual` for the supervisor to work without an API key. When the campaign pauses, it prints a `<hash>.request.json` path. That JSON contains the complete instructions, input, requested model and request ID.

1. Submit the request to the configured model and ask for the response object specified in its instructions.
2. In the directory containing the request file, create `<hash>.response.json` with the structure below. Copy the complete request ID and model from the request.
3. Resume the campaign. The harness reads the response object and validates it against the same scientific contract used for automated replies.

```json
{
  "request_id": "<copy the request_id>",
  "model": "gpt-6.2-sol",
  "response": {}
}
```

The empty object in the example is a placeholder for the complete response. A changed request produces a different ID. The bridge checks the ID and model field against the original request. The model field records the model you report using when you supply the response.

## Verification

The CPU demo uses deterministic mock roles. Transport tests exercise the documented Antigravity and OpenAI protocol shapes without credentials or billable model calls. Live provider authentication, model availability for a given account, and hosted provider behavior require verification on the eventual research host.
