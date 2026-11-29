# Deploying the agentfold routing gateway (G4)

The gateway is an OpenAI-compatible proxy: point any harness's `base_url` at it
(`model="agentfold-auto"`) and it routes cheap→verify→escalate underneath, across
providers, with optional shadow measurement and a quality floor.

## 1. Run it

### Docker (recommended)
```bash
docker build -t agentfold-gateway .
docker run -p 8000:8000 \
  -e ANTHROPIC_API_KEY=sk-ant-... \
  -e OPENAI_API_KEY=sk-...                 # only if a route uses OpenAI \
  -e AGENTFOLD_MAX_USD=100 \               # process-wide spend backstop \
  -e GATEWAY_BUDGET_DB=/data/budget.db \   # persistent per-key caps \
  -e GATEWAY_EVENTS_LOG=/data/events.jsonl \
  -e GATEWAY_EVENTS_MAX_BYTES=50000000 \   # rotate the events log at ~50 MB \
  -v "$PWD/mygateway.json:/config/gateway.json:ro" \
  -v agentfold-data:/data \
  agentfold-gateway
```

### Without Docker
```bash
pip install ".[gateway,anthropic,openai]"
AGENTFOLD_MAX_USD=100 GATEWAY_BUDGET_DB=budget.db \
  python -m agentfold.gateway mygateway.json --host 0.0.0.0 --port 8000
```

Then any OpenAI client works unchanged except two fields:
```python
OpenAI(base_url="http://your-host:8000/v1", api_key="<a gateway key>")
```

## 2. Config file (`gateway.json`)
```json
{
  "routes": {
    "agentfold-auto": {
      "cheap": "anthropic/claude-haiku-5-5",
      "full":  "anthropic/claude-sonnet-5-5",
      "verifier": "binary",
      "agreement": "llm",
      "agreement_model": "claude-sonnet-5-5",
      "cache": false
    }
  },
  "keys": {
    "sha256:<hex of the real key>": {
      "mode": "shadow",
      "route": "agentfold-auto",
      "monthly_cap_usd": 500,
      "on_cap": "fail_open",
      "rpm": 600,
      "min_agreement": 0.95,
      "monitor_sample": 0.1
    }
  },
  "prices": {
    "gpt-4o": { "input": 2.50, "cache_read": 1.25, "cache_write": 2.50, "output": 10.00 }
  }
}
```
Every model a route references **must** have a price (built-in Claude prices, or a
`prices` entry) — the gateway refuses to start otherwise (it will not mis-price).

**Providers.** Prefix a model with its provider: `anthropic/…` (default), `openai/…`,
or `gemini/…`. Gemini goes through Google's OpenAI-compatible endpoint and needs
`GEMINI_API_KEY` (a free-tier key from Google AI Studio works — set its `prices` to
`0` and it's a $0 cheap tier). Example cross-provider route:
```json
"routes": { "agentfold-auto": {
  "cheap": "gemini/gemini-flash-lite-latest", "full": "anthropic/claude-sonnet-5-5",
  "verifier": "binary", "agreement": "heuristic" } },
"prices": { "gemini-flash-lite-latest": { "input": 0.0, "output": 0.0 } }
```
Use a model id your key actually serves — availability varies by key/tier. List
them with the OpenAI-compatible endpoint (ids come back prefixed `models/`; the
bare alias like `gemini-flash-lite-latest` also works):
`OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key=…).models.list()`.

## 3. Keys at rest (hashing)
Store keys as `sha256:<hex>` so the config file holds no plaintext:
```bash
printf '%s' "sk-the-real-key" | shasum -a 256   # -> paste as "sha256:<hex>"
```
The client still sends the real key as the Bearer token; the gateway hashes and
matches it. Plaintext keys also work (dev).

## 4. TLS
Terminate TLS at a reverse proxy in front of the gateway (the app serves plain
HTTP). Minimal Caddy example:
```
gw.example.com {
    reverse_proxy localhost:8000
}
```
(or nginx / an ALB). Never expose the gateway directly on the public internet.

## 5. Knobs
| Env | Meaning |
|---|---|
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY` | provider keys (never logged) |
| `AGENTFOLD_MAX_USD` | process-wide spend backstop; set high and rely on per-key caps |
| `GATEWAY_BUDGET_DB` | SQLite path for per-key caps that survive restart |
| `GATEWAY_EVENTS_LOG` | per-request event log (feeds the dashboard) |
| `GATEWAY_EVENTS_MAX_BYTES` | rotate the events log at this size (0 = never) |
| `GATEWAY_HOST` / `GATEWAY_PORT` | bind address |

Request behavior:

- `max_tokens` / `max_completion_tokens`, `stop`, `temperature` and `response_format`
  are forwarded. Without `max_tokens`, answers are capped at 4096 tokens.
- Claude models do not take a non-default `temperature`; it is not sent, and the
  response carries `x-agentfold-ignored: temperature`. A `response_format` other than
  `text` is refused (400) by Claude models.
- Text only: image, audio and file content parts are refused with a 400.
- `monthly_cap_usd` applies per calendar month (UTC).

Per-key config knobs: `mode` (shadow|active), `monthly_cap_usd` + `on_cap`
(fail_open|reject), `rpm` (rate limit, 0 = unlimited), `min_agreement` +
`monitor_sample` (active quality floor), `stream_passthrough`.

## 6. Savings dashboard
```bash
python -m agentfold.gateway.dashboard /data/events.jsonl --by-key \
  --since 2026-11-01T00:00:00+00:00            # window / per-tenant breakdown
python -m agentfold.gateway.dashboard /data/events.jsonl --html report.html
```
Reports saving, tier split, measured cheap-vs-full agreement (the quality number),
active escalation, quality-floor forcing, and error counts.

## 7. Scaling notes (honest limits)
- **Per-key budget caps** persist and are shared across workers via the SQLite DB
  (`GATEWAY_BUDGET_DB`).
- **The quality-floor controller state is in-memory per process.** For a single
  instance (any number of threads) it works as proven. Across *multiple replicas*
  each replica learns its own tightening — run a single replica, use sticky
  routing, or treat shared controller state as future work. Budget correctness is
  unaffected (it's in SQLite).
- The events log is append-only JSONL with size rotation; for long-term analytics,
  ship rotated files to your log store.
