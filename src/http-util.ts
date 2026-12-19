import type { IncomingMessage, ServerResponse } from "node:http";
import { RejectedError } from "./scheduler/exclusivity.ts";

/** Read an HTTP request body up to `limit` bytes, rejecting with 413 if exceeded. */
export async function readBody(req: IncomingMessage, limit: number): Promise<Buffer> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const c of req) {
    const buf = c as Buffer;
    total += buf.length;
    if (total > limit) throw new RejectedError(413, `body larger than ${limit} bytes`);
    chunks.push(buf);
  }
  return chunks.length === 1 ? chunks[0]! : Buffer.concat(chunks);
}

/** Write a chunk waiting for drain; returns false if the client stops reading within `ms` or closes. */
export async function writeDrained(res: ServerResponse, chunk: Uint8Array | string, ms: number): Promise<boolean> {
  if (res.destroyed) return false;
  if (res.write(chunk)) return true;
  return new Promise((resolve) => {
    const done = (ok: boolean) => {
      clearTimeout(t);
      res.off("drain", onDrain);
      res.off("close", onClose);
      resolve(ok);
    };
    const onDrain = () => done(true);
    const onClose = () => done(false);
    const t = setTimeout(() => done(false), ms);
    res.on("drain", onDrain);
    res.on("close", onClose);
  });
}

/** Zero-copy Uint8Array view over a Node Buffer suitable for Fetch BodyInit. */
export function bufferView(buf: Buffer): Uint8Array<ArrayBuffer> {
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength) as Uint8Array<ArrayBuffer>;
}
