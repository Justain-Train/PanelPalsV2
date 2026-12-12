import { isStreamEvent, type StreamEvent } from "./protocol";

export class NdjsonError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NdjsonError";
  }
}

const MAX_LINE_CHARS = 8 * 1024 * 1024;

function parseLine(line: string): StreamEvent {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    throw new NdjsonError("Invalid stream line (not JSON)");
  }
  if (!isStreamEvent(parsed)) throw new NdjsonError("Invalid stream event");
  return parsed;
}

export async function* readNdjson(body: ReadableStream<Uint8Array>): AsyncGenerator<StreamEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl = buffer.indexOf("\n");
      while (nl >= 0) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (line) yield parseLine(line);
        nl = buffer.indexOf("\n");
      }
      if (buffer.length > MAX_LINE_CHARS) throw new NdjsonError("Response line too large");
    }
    buffer += decoder.decode();
    const rest = buffer.trim();
    if (rest) yield parseLine(rest);
  } finally {
    reader.cancel().catch(() => undefined);
  }
}
