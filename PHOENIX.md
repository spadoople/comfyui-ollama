# Phoenix tracing (spadoople fork)

This fork adds optional [Arize Phoenix](https://github.com/Arize-ai/phoenix) tracing
for `OllamaGenerateV2` and `OllamaChat`. Tracing is **fail-open**: if Phoenix is
not configured, down, or packages are missing, ComfyUI generation continues.

Upstream: [stavsap/comfyui-ollama](https://github.com/stavsap/comfyui-ollama)

## Install (git — not ComfyUI Manager)

Install as a git clone so Manager updates do not overwrite customizations:

```bash
cd /mnt/f/ComfyUI/custom_nodes
mv comfyui-ollama comfyui-ollama.manager-backup   # if migrating from Manager
# Move the backup OUT of custom_nodes (ComfyUI loads every folder here):
mv comfyui-ollama.manager-backup /mnt/f/ComfyUI/custom_nodes/.disabled/
git clone https://github.com/spadoople/comfyui-ollama.git
cd comfyui-ollama
git remote add upstream https://github.com/stavsap/comfyui-ollama.git

/mnt/f/ComfyUI/scripts/venv/bin/pip install -r requirements.txt
```

Or use the homelab helper: `scripts/workstation/install-comfyui-ollama.sh` in
[spadoople/homelab](https://github.com/spadoople/homelab).

**Do not** re-enable ComfyUI Manager auto-update for this node.

## Environment variables

Set before starting ComfyUI (system env, `.env` beside ComfyUI, or launcher script):

| Variable | Example | Purpose |
|----------|---------|---------|
| `PHOENIX_ENABLED` | `1` | Master switch (off by default; requires a valid explicit endpoint and tracing packages) |
| `PHOENIX_PROJECT_NAME` | `comfyui-ollama` | Phoenix project |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://192.168.6.124:4317` | Explicit collector; falls back to `OTEL_EXPORTER_OTLP_ENDPOINT` if unset or empty |
| `PHOENIX_API_KEY` | *(System API key)* | Required when Phoenix auth is enabled |
| `PHOENIX_CAPTURE_CONTENT` | `1` | Off by default; opt in to full content only for an explicitly configured trusted IP |
| `PHOENIX_BATCH` | `0` | `0` = export each span immediately (easier debugging) |
| `PHOENIX_CONTENT_LIMIT` | `20000` | Max chars per text attribute |
| `PHOENIX_SESSION_PREFIX` | `flux-lora` | Optional namespace for locally derived session IDs in content mode |
| `PHOENIX_TAGS` | `lora-select,dev` | Extra comma-separated Phoenix filter tags in content mode |

Homelab Phoenix UI: `https://phoenix.infra.realemail.app`

### Collector transport and content policy

- Use `http://192.168.6.124:4317` for OTLP/gRPC (no path) or
  `http://192.168.6.124:6006/v1/traces` for an OTLP/HTTP receiver. Use the
  actual receiver's port and full path; don’t append `/v1/traces` to a gRPC port.
- Without a valid explicit HTTP(S) collector URL, tracing is disabled. This fork
  does not fall back to a default endpoint or let `.env.phoenix` choose the
  collector; implicit routing could send telemetry or credentials to an
  unintended destination. Configure authentication for that destination; on
  SDKs that discover credentials, set `PHOENIX_DISCOVER_CONFIG=false` if only
  process-provided credentials should be used.
- Content capture requires both `PHOENIX_CAPTURE_CONTENT=1` and a literal
  loopback, RFC1918 IPv4, or IPv6 ULA address in that URL. `localhost` and other
  DNS names never qualify. The endpoint and capture decision are fixed at first
  tracing initialization. Restart ComfyUI to apply changes.
- A private address is not proof of collector identity or physical locality.
  Enable content only if you trust the receiver and its network path. Any proxy
  or tunnel must be under your control, must not redirect or relay traces to an
  untrusted destination, and must protect content in transit and at rest. Use
  authenticated transport with TLS where appropriate. Content mode can include
  prompts, replies, thinking, input image previews, invocation options, exception
  class names, and request identifiers. Exception messages and stack traces
  are not exported in either mode. Oversized images are downscaled and encoded
  as bounded JPEG previews for tracing only; Ollama still receives the original input.
- Metadata-only spans retain fixed node/LLM labels, counts, timings, and status.
  They omit prompt/response text, detailed errors, invocation options, model and
  request identifiers, tags, and request URLs. Project names are operator-defined
  routing labels; keep them free of sensitive data.

### Optional Windows Credential Manager fallback

`PHOENIX_API_KEY` takes precedence. With no process API key, Windows launcher
configuration can opt in to a Credential Manager lookup by setting all three:

- `PHOENIX_WINDOWS_CREDENTIAL_ENDPOINT`: exactly the explicit collector URL,
  including the scheme, port, and path as configured, if present.
- `PHOENIX_WINDOWS_CREDENTIAL_SERVICE` and `PHOENIX_WINDOWS_CREDENTIAL_USERNAME`:
  the service and username for a credential provisioned locally for that collector.

The lookup uses the Windows vault backend from the optional `keyring` package in
ComfyUI's Python environment. A missing package, missing credential, or endpoint
mismatch skips the fallback. Use a receiver and transport you control; do not
configure a redirecting receiver. This does not change the content-capture gate.

### UmeAiRT launcher file pattern

If you start ComfyUI with `UmeAiRT-Start-ComfyUI.bat`, these one-line files under
`F:\ComfyUI\scripts\` are loaded automatically (same pattern as the API key):

| File | Sets |
|------|------|
| `phoenix_collector_endpoint` | `PHOENIX_COLLECTOR_ENDPOINT` |
| `phoenix_api_key` | `PHOENIX_API_KEY` |
| `phoenix_session_prefix` | `PHOENIX_SESSION_PREFIX` |
| `phoenix_tags` | `PHOENIX_TAGS` |

## Sessions

In content mode, Phoenix **Sessions** group related traces into a conversation-style thread.
A nonempty ambient OpenTelemetry session ID takes precedence and is used as-is.
Otherwise, the nodes derive session IDs as follows:

| Node | Session ID | Groups |
|------|------------|--------|
| `OllamaGenerateV2` | `comfyui-prompt:<prompt_id>` | All Ollama generate calls in one ComfyUI queue run |
| `OllamaChat` | `ollama-chat:<session_key>` | Multi-turn chat history across workflow runs |

With `PHOENIX_SESSION_PREFIX=flux-lora`, session IDs become
`flux-lora:comfyui-prompt:<prompt_id>`.

## Tags and metadata

Content-mode spans get Phoenix filter tags:

- `node-type:OllamaGenerateV2` or `node-type:OllamaChat`
- `model:<ollama-model-name>`
- `workflow:<comfyui-prompt-id>` when ComfyUI execution context is available
- Any extras from `PHOENIX_TAGS` (comma-separated)

OpenInference `metadata` JSON on each span includes `comfy.prompt_id`,
`comfy.node_id`, and `llm.model_name` for structured filtering.

View in Phoenix → **Sessions** tab. Spans also include `comfy.prompt_id` and
`comfy.node_id` for filtering in the Traces view.

## Verify

After one `OllamaGenerateV2` run, open Phoenix → project `comfyui-ollama`:

- Span kind **LLM** (not Unknown)
- Non-zero token counts
- Readable input/output messages only with content capture explicitly enabled;
  otherwise no message text, session IDs, or detailed errors

## Merge upstream releases

```bash
cd /mnt/f/ComfyUI/custom_nodes/comfyui-ollama
git fetch upstream
git merge upstream/main
# Resolve conflicts in CompfyuiOllama.py if upstream touched the same regions
git push origin main
```

Phoenix helpers are marked in `CompfyuiOllama.py`:

```text
# --- Phoenix tracing helpers (explicit collector opt-in) ---
...
# --- End Phoenix tracing helpers ---
```
