# Fix Streaming Disconnect (BrokenPipe)

## Problem

When Cursor sends a large request (e.g., 270+ messages with `effort=high`), DeepSeek's thinking phase can take 30-120+ seconds before producing the first response token. During this entire window, the proxy sent **zero bytes** to Cursor — no headers, no keepalive. Cursor's HTTP client hit its idle timeout, disconnected with `[Errno 32] Broken pipe`, and immediately retried the same request.

This created a **credit-burning retry storm**: each retry started a fresh upstream request to DeepSeek, consuming credits for every attempt. The cycle repeated until one attempt completed within Cursor's timeout window.

## Symptoms

Repeated warnings in the proxy console output:

```
┌ request model=deepseek-v4-pro effort=high messages=270
├ context status=ok reasoning_context=124
└ ⠏WARNING client disconnected while sending streaming response chunk: [Errno 32] Broken pipe
┌ request model=deepseek-v4-pro effort=high messages=270    ← retry
├ context status=ok reasoning_context=124
└ ⠏WARNING client disconnected while sending streaming response chunk: [Errno 32] Broken pipe
...
```

Two failure modes:
1. **"sending streaming response headers"** — DeepSeek responded, but Cursor already disconnected while waiting.
2. **"sending streaming response chunk"** — First chunk arrived, but Cursor disconnected mid-think or during early streaming.

## Root Cause

The proxy waited for `urlopen()` to return (receiving the upstream response) before sending *anything* to Cursor. During DeepSeek's long thinking phase, the TCP connection was completely idle. Cursor's SSE client interpreted this as a dead connection and timed out.

## Solution

### Part A: SSE Keepalive Heartbeats (Primary Fix)

The proxy now sends SSE response headers to Cursor **immediately** upon receiving the request, then periodically emits `: keepalive` comment lines on the SSE connection while waiting for DeepSeek to respond. SSE clients (including Cursor's) ignore comment-only lines, but they count as TCP activity, keeping the connection alive through the long thinking phase.

**How it works:**

```
Before (broken):
  Cursor ──POST──→ Proxy ──urlopen()──→ DeepSeek (thinking...)
           ← silence (30-120s) ←          ← ... still thinking
           ✗ TIMEOUT / BrokenPipe          ← first chunk arrives too late

After (fixed):
  Cursor ──POST──→ Proxy ───200+SSE headers──→
           ← text/event-stream headers ←
           ← : keepalive (every 15s)   ←     Proxy ──urlopen()──→ DeepSeek
           ← : keepalive               ←            ← thinking...
           ← : keepalive               ←            ← still thinking
           ← data: {"choices":[...]}   ←            ← first chunk!
```

**Console output:** Heartbeats are logged so you can see them firing:

```
┌ request model=deepseek-v4-pro effort=high messages=270
├ context status=ok reasoning_context=124
heartbeat sent (elapsed=15.0s)
heartbeat sent (elapsed=30.0s)
heartbeat sent (elapsed=45.0s)
└ stats   prompt=... output=... reasoning=... cache_hit=...
```

### Part B: Retry Storm Dedup (Safety Net)

Even with heartbeats, extreme cases could trigger retries. The proxy now tracks in-flight request fingerprints and rejects duplicate attempts with `429 Too Many Requests` + `Retry-After` header. This prevents credit-burning retry storms.

**How it works:**
- Each request is fingerprinted by (model, effort, message count, first/last user message, API key prefix).
- If an identical fingerprint is already in-flight, the proxy returns `429` immediately — no upstream call is made.
- Fingerprints auto-expire after `retry_dedup_max_age` seconds (default 300s) to prevent stale entries from blocking legitimate requests.

### Part C: BrokenPipe Logging

Repeated `client disconnected` warnings within a 2-second window for the same context are downgraded from `WARNING` to `DEBUG`, reducing log noise during retry storms.

## Configuration

**New settings** (configurable via YAML config or CLI flags):

| Setting | Default | Description |
|---------|---------|-------------|
| `heartbeat_interval` | `15.0` | Seconds between SSE keepalive heartbeats |
| `retry_dedup` | `true` | Reject duplicate in-flight requests with 429 |
| `retry_dedup_max_age` | `300.0` | Seconds before stale in-flight entries auto-clean |

**YAML config example:**

```yaml
heartbeat_interval: 10.0
retry_dedup: true
retry_dedup_max_age: 300.0
```

**CLI flags:**

```
--heartbeat-interval 10.0
--retry-dedup / --no-retry-dedup
--retry-dedup-max-age 300.0
```

## Non-Streaming Requests

This feature only activates for requests with `stream: true`. Non-streaming (regular JSON) requests are completely unaffected.
