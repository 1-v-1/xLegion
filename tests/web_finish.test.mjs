// Run with: node --test tests/web_finish.test.mjs
// The notice under a reply that ended early (web/js/finish.js).
import assert from "node:assert/strict";
import test from "node:test";
import { replyNotice } from "../web/js/finish.js";

test("a normal finish has no notice", () => {
  assert.equal(replyNotice({ finish: "stop", hasAnswer: true }), null);
});

test("the token limit names the limit, with or without an answer", () => {
  assert.deepEqual(replyNotice({ finish: "length", hasAnswer: false, limit: 4096 }), {
    kind: "warn",
    text: "Stopped at the 4096-token limit (max tokens) before the answer. Raise it in Settings.",
  });
  assert.deepEqual(replyNotice({ finish: "length", hasAnswer: true, limit: 512 }), {
    kind: "warn",
    text: "Stopped at the 512-token limit (max tokens). Raise it in Settings.",
  });
  // No usable limit: say so without a number.
  assert.equal(
    replyNotice({ finish: "length", hasAnswer: true, limit: null }).text,
    "Stopped at the token limit (max tokens). Raise it in Settings.",
  );
  assert.equal(replyNotice({ finish: "length", limit: "lots" }).kind, "warn");
});

test("an error wins over everything else and keeps its message", () => {
  assert.deepEqual(replyNotice({ error: "boom", finish: "length", stopped: true, hasAnswer: true }), {
    kind: "error",
    text: "boom",
  });
});

test("Stop is only noted when no answer arrived", () => {
  assert.equal(replyNotice({ stopped: true, hasAnswer: true }), null);
  assert.deepEqual(replyNotice({ stopped: true, hasAnswer: false }), {
    kind: "info",
    text: "Stopped before the answer.",
  });
});

test("a stream without a finish_reason, and a finish without an answer, are noted", () => {
  assert.equal(replyNotice({ finish: null, hasAnswer: true }).text, "The stream ended before the reply finished.");
  assert.equal(replyNotice({ finish: "stop", hasAnswer: false }).text, "The model finished without an answer.");
});
