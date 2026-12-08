import { createHash, randomBytes } from "node:crypto";
import { closeSync, fsyncSync, mkdirSync, openSync, readFileSync, renameSync, statSync, utimesSync, writeSync } from "node:fs";
import { dirname, join } from "node:path";

/**
 * Content-addressed blobs: bytes stored under lowercase hex sha256, immutable, published with
 * temp file + fsync + rename + dir fsync.
 */

export const SHA = /^[0-9a-f]{64}$/;

export const sha256 = (b: Buffer) => createHash("sha256").update(b).digest("hex");

export class Blobs {
  readonly dir: string;

  constructor(dataRoot: string) {
    this.dir = join(dataRoot, "blobs");
    mkdirSync(this.dir, { recursive: true });
  }

  path(sha: string): string {
    if (!SHA.test(sha)) throw new Error(`not a sha256: ${sha}`);
    return join(this.dir, sha.slice(0, 2), sha);
  }

  has(sha: string): boolean {
    try {
      return statSync(this.path(sha)).isFile();
    } catch {
      return false;
    }
  }

  /**
   * Mark an existing blob as recently used (its mtime is what retention GC looks at) so a client
   * that found it with HEAD or a deduplicated PUT can still reference it from a later task.
   */
  touch(sha: string): boolean {
    if (!this.has(sha)) return false;
    const now = new Date();
    utimesSync(this.path(sha), now, now);
    return true;
  }

  read(sha: string): Buffer {
    return readFileSync(this.path(sha));
  }

  /** Store bytes; returns their sha256. Existing blobs are never overwritten. */
  put(bytes: Buffer, expected?: string): string {
    const sha = sha256(bytes);
    if (expected !== undefined && expected !== sha) throw new Error(`content hash is ${sha}, not ${expected}`);
    const path = this.path(sha);
    if (this.touch(sha)) return sha;
    mkdirSync(dirname(path), { recursive: true });
    const tmp = `${path}.${randomBytes(6).toString("hex")}.tmp`;
    const fd = openSync(tmp, "w");
    try {
      writeSync(fd, bytes);
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    renameSync(tmp, path);
    const dfd = openSync(dirname(path), "r");
    try {
      fsyncSync(dfd);
    } finally {
      closeSync(dfd);
    }
    return sha;
  }
}
