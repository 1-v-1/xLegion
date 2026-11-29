// Pure helper for chat.js: the notice shown under a reply that did not end normally.
// Kept on the stored message (`notice`), so it shows again after a reload.

/**
 * The notice for a finished, stopped or failed reply, or null when it ended normally.
 * `finish` is the last finish_reason the server sent (null if none arrived), `error` the
 * message of a failed request or stream (null if none), `stopped` true when the user pressed
 * Stop, `hasAnswer` whether any answer text (not reasoning) arrived, `limit` the max_tokens the
 * request asked for or, without one, the completion tokens the server counted (null if neither).
 * Returns {kind: "error" | "warn" | "info", text}.
 */
export function replyNotice({ finish = null, error = null, stopped = false, hasAnswer = false, limit = null }) {
  if (error) return { kind: "error", text: error };
  if (stopped) return hasAnswer ? null : { kind: "info", text: "Stopped before the answer." };
  if (finish === "length") {
    const size = Number.isInteger(limit) && limit > 0 ? `${limit}-token` : "token";
    const where = hasAnswer ? "" : " before the answer";
    return { kind: "warn", text: `Stopped at the ${size} limit (max tokens)${where}. Raise it in Settings.` };
  }
  if (finish === null) return { kind: "warn", text: "The stream ended before the reply finished." };
  if (!hasAnswer) return { kind: "warn", text: "The model finished without an answer." };
  return null;
}
