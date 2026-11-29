// The only file that talks to the server. Only our own API: /v1/models and /v1/chat/completions.
import { parseSse } from "./sse.js";
import { getSettings } from "./settings.js";

// How long to wait for the end of the body after `data: [DONE]` before cancelling it.
const DRAIN_MS = 2000;

// The API key from the settings dialog, sent as Bearer when set (the server may require one).
function authHeader() {
  const key = getSettings().apiKey.trim();
  return key ? { authorization: `Bearer ${key}` } : {};
}

export async function listModels() {
  const res = await fetch("/v1/models", { headers: authHeader() });
  if (!res.ok) throw new Error(await errorMessage(res));
  return (await res.json()).data;
}

// Async generator of chat.completion.chunk objects. Pass an AbortSignal to stop early (the
// generator then throws an AbortError). An error the server sends inside the stream
// ({"error": {...}}) is yielded like a chunk; a connection that drops mid-reply throws an Error
// that says so, with the browser's own message ("network error", "Error in input stream").
export async function* streamChat(body, signal) {
  let res;
  try {
    res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json", ...authHeader() },
      body: JSON.stringify({ ...body, stream: true, stream_options: { include_usage: true } }),
      signal,
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new Error(`Cannot reach the server (${err.message}).`);
  }
  if (!res.ok) throw new Error(await errorMessage(res));
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let ended = false; // the body was read to its end
  async function* text() {
    for (;;) {
      let part;
      try {
        part = await reader.read();
      } catch (err) {
        if (err.name === "AbortError") throw err;
        throw new Error(`The connection closed before the reply finished (${err.message}).`);
      }
      if (part.done) {
        ended = true;
        return;
      }
      yield part.value;
    }
  }
  let complete = false; // `[DONE]` or the end of the body was reached
  try {
    yield* parseSse(text());
    complete = true;
  } finally {
    if (ended) {
      // nothing left to read
    } else if (complete) {
      await drain(reader);
    } else {
      reader.cancel().catch(() => {}); // the caller stopped early or the stream failed
    }
  }
}

// After `[DONE]` only the end of the chunked body is left: read it, so the request completes
// instead of showing up as cancelled; a server that keeps the body open is cut off.
async function drain(reader) {
  const timer = setTimeout(() => reader.cancel().catch(() => {}), DRAIN_MS);
  try {
    while (!(await reader.read()).done) {
      // events after [DONE] are ignored
    }
  } catch {
    // the connection dropped after the reply was complete: nothing is lost
  } finally {
    clearTimeout(timer);
  }
}

// The server's error body is {"error": {"message": ...}}.
async function errorMessage(res) {
  try {
    const body = await res.json();
    if (body?.error?.message) return body.error.message;
  } catch {
    // not JSON
  }
  return `HTTP ${res.status} ${res.statusText}`;
}
