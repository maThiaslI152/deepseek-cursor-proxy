# Architecture

DeepSeek Cursor Proxy is a local OpenAI-compatible HTTP proxy that connects Cursor IDE to DeepSeek thinking models. It runs on `ThreadingHTTPServer` (stdlib, synchronous, threaded).

## Module Map

| Module | Role |
|--------|------|
| `server.py` | HTTP proxy server: request handling, forwarding, response rewriting, streaming |
| `transform.py` | Request/response transformation, reasoning repair, recovery logic |
| `streaming.py` | SSE streaming: `StreamAccumulator` and `CursorReasoningDisplayAdapter` |
| `config.py` | YAML config loading, `ProxyConfig` frozen dataclass with defaults |
| `reasoning_store.py` | SQLite-backed `reasoning_content` cache with scoped/portable keys |
| `tunnel.py` | Ngrok tunnel management for public HTTPS URL |
| `trace.py` | Structured request tracing (JSON files on disk) |
| `logging.py` | Console logging, `TerminalSpinner` animation |

## Request Lifecycle

```
Cursor POST /v1/chat/completions
  ├─ do_POST()                         (server.py)
  │   ├─ _read_json_body()             validate + parse JSON
  │   ├─ prepare_upstream_request()    (transform.py)
  │   │   ├─ Normalize messages, tool calls, tool_choice
  │   │   ├─ Inject thinking / reasoning_effort params
  │   │   ├─ Patch missing reasoning_content from SQLite cache
  │   │   └─ Handle recovery strategies (recover/reject)
  │   ├─ [NEW] InFlightTracker.acquire()   reject duplicates (429)
  │   ├─ [NEW] Send early SSE headers      if streaming
  │   ├─ [NEW] Start heartbeat thread      keeps Cursor connected
  │   ├─ urlopen(upstream_request)         forward to DeepSeek
  │   └─ [NEW] Stop heartbeat thread
  │
  ├─ _proxy_streaming_response()       (server.py) — streaming
  │   ├─ [NEW] Skip headers if already sent
  │   ├─ readline() loop               read upstream SSE lines
  │   ├─ _rewrite_sse_line()           rewrite each SSE chunk
  │   │   ├─ Ingest into StreamAccumulator
  │   │   ├─ Rewrite model name
  │   │   ├─ Mirror reasoning_content → visible content (if enabled)
  │   │   └─ Cache reasoning in SQLite mid-stream
  │   └─ Store partial reasoning on premature exit
  │
  └─ _proxy_regular_response()         (server.py) — non-streaming
      ├─ read_response_body()
      ├─ rewrite_response_body()       (transform.py)
      └─ _write_to_client()
```

## Threading Model

- **`ThreadingHTTPServer`**: one thread per incoming request.
- **Heartbeat thread** (daemon): spawned per streaming request during the `urlopen()` blocking period. Writes SSE keepalive comments every N seconds. Stopped via `threading.Event` when upstream responds.
- **Lock (`write_lock`)**: shared between the main request thread and the heartbeat thread to prevent concurrent writes to `self.wfile`. Held for microseconds (write ~15 bytes, flush).

```
Main thread:    ┌─ send early SSE headers ─┐  ┌─ urlopen() blocked ─┐  ┌─ stream chunks ─┐
Heartbeat:                                        └─ : keepalive every 15s ─┘
```

## SSE Streaming Pipeline

```
Upstream SSE line (bytes)
  → _rewrite_sse_line()
    → json.loads() → chunk dict
    → StreamAccumulator.ingest_chunk()          # accumulate deltas
    → CursorReasoningDisplayAdapter.rewrite_chunk()  # mirror reasoning
    → rewrite model name
    → sse_data() → bytes
  → _write_to_client(flush=True)                # send to Cursor
```

`StreamAccumulator` tracks per-choice deltas (role, content, reasoning_content, tool_calls) and can store accumulated reasoning into the SQLite cache at three levels:
- `store_reasoning()` — all choices at stream end
- `store_finished_reasoning()` — only choices with `finish_reason` set
- `store_ready_reasoning()` — finished choices OR those with identified tool calls (mid-stream)

## Reasoning Cache

- **Storage**: SQLite database at `~/.deepseek-cursor-proxy/reasoning_content.sqlite3`.
- **Scoping**: Keys are SHA-256 of conversation prefix + model config + API key hash → prevents cross-conversation leakage.
- **Persistence**: Reasoning is cached as the stream progresses, including partial reasoning on client disconnect (so Stop doesn't discard reasoning already received).
- **Expiry**: Configurable max age (default 30 days) and max rows (default 100K).

## Configuration Surface

| Source | Priority |
|--------|----------|
| CLI flags (`--host`, `--port`, ...) | Highest |
| YAML config file (`~/.deepseek-cursor-proxy/config.yaml`) | Medium |
| Built-in defaults (`config.py`) | Lowest |

Key config fields (new in heartbeat feature):
- `heartbeat_interval` (float, default 15.0): seconds between SSE keepalive comments
- `retry_dedup` (bool, default True): reject duplicate in-flight requests with 429
- `retry_dedup_max_age` (float, default 300.0): seconds before stale in-flight entries are cleaned
