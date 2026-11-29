// Run with: node --test tests/web_stream.test.mjs
// The SSE parser (web/js/sse.js) and how streamChat (web/js/api.js) ends a stream: read to the
// end after [DONE], errors from a dropped connection or an unreachable server named as such.
import assert from "node:assert/strict";
import test from "node:test";
import { streamChat } from "../web/js/api.js";
import { parseSse } from "../web/js/sse.js";

async function* chunks(...parts) {
  yield* parts;
}

async function collect(gen) {
  const out = [];
  for await (const v of gen) out.push(v);
  return out;
}

test("parseSse joins events split anywhere and stops at [DONE]", async () => {
  const got = await collect(parseSse(chunks('data: {"a"', ":1}\r\n\r\n: comment\n", "data: [DONE]\n\ndata: {}\n\n")));
  assert.deepEqual(got, [{ a: 1 }]);
});

test("parseSse flushes a last event without a blank line", async () => {
  assert.deepEqual(await collect(parseSse(chunks("data: 2\n\ndata: 3"))), [2, 3]);
});

test("parseSse names a malformed event", async () => {
  await assert.rejects(collect(parseSse(chunks('data: {"cut\n\n'))), /malformed stream event/);
});

// A fetch stub whose body sends `parts` and then, if given, fails with `fail`. Records whether
// the body was read to its end or cancelled.
function stubFetch(parts, { fail = null, keepOpen = false } = {}) {
  const seen = { cancelled: false, ended: false };
  globalThis.fetch = async () => {
    const enc = new TextEncoder();
    let i = 0;
    const body = new ReadableStream({
      pull(c) {
        if (i < parts.length) return c.enqueue(enc.encode(parts[i++]));
        if (fail) return c.error(fail);
        if (keepOpen) return new Promise(() => {});
        seen.ended = true;
        c.close();
      },
      cancel() {
        seen.cancelled = true;
      },
    });
    return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
  };
  return seen;
}

const event = (v) => `data: ${JSON.stringify(v)}\n\n`;

test("streamChat reads the body to its end after [DONE] instead of cancelling it", async () => {
  const seen = stubFetch([event({ n: 1 }), "data: [DONE]\n\n", ""]);
  assert.deepEqual(await collect(streamChat({})), [{ n: 1 }]);
  assert.equal(seen.ended, true);
  assert.equal(seen.cancelled, false);
});

test("streamChat yields an error event like a chunk", async () => {
  stubFetch([event({ error: { message: "no room" } }), "data: [DONE]\n\n"]);
  assert.deepEqual(await collect(streamChat({})), [{ error: { message: "no room" } }]);
});

test("streamChat says the connection closed when the body fails mid-reply", async () => {
  stubFetch([event({ n: 1 })], { fail: new TypeError("network error") });
  const got = [];
  await assert.rejects(
    (async () => {
      for await (const c of streamChat({})) got.push(c);
    })(),
    { message: "The connection closed before the reply finished (network error)." },
  );
  assert.deepEqual(got, [{ n: 1 }]);
});

test("streamChat cancels the body when the caller stops reading", async () => {
  const seen = stubFetch([event({ n: 1 }), event({ n: 2 })], { keepOpen: true });
  for await (const c of streamChat({})) {
    assert.deepEqual(c, { n: 1 });
    break;
  }
  await new Promise((r) => setTimeout(r, 10)); // the cancel reaches the body through the decoder pipe
  assert.equal(seen.cancelled, true);
});

test("streamChat names an unreachable server", async () => {
  globalThis.fetch = async () => {
    throw new TypeError("Failed to fetch");
  };
  await assert.rejects(collect(streamChat({})), { message: "Cannot reach the server (Failed to fetch)." });
});
