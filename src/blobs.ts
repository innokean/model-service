import { createHash, randomBytes } from "node:crypto";
import {
  closeSync,
  createReadStream,
  fsyncSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statfsSync,
  statSync,
  utimesSync,
  writeSync,
  type ReadStream,
} from "node:fs";
import { mkdir, open, rename, stat, unlink, utimes, type FileHandle } from "node:fs/promises";
import { dirname, join } from "node:path";

/**
 * Content-addressed blobs: bytes stored under lowercase hex sha256, immutable, published with
 * temp file + fsync + rename + dir fsync. Supports streaming PUT/GET and mtime refresh on
 * dedup/HEAD/GET so periodic GC never races active uploads or re-uploads.
 */

export const SHA = /^[0-9a-f]{64}$/;

export const sha256 = (b: Buffer) => createHash("sha256").update(b).digest("hex");

export class BlobError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

function writeAllSync(fd: number, buf: Buffer): void {
  let offset = 0;
  while (offset < buf.length) {
    const written = writeSync(fd, buf, offset, buf.length - offset);
    if (written <= 0) throw new BlobError(500, `short write: wrote ${offset} of ${buf.length} bytes`);
    offset += written;
  }
}

async function writeAllAsync(fh: FileHandle, buf: Buffer): Promise<void> {
  let offset = 0;
  while (offset < buf.length) {
    const { bytesWritten } = await fh.write(buf, offset, buf.length - offset);
    if (bytesWritten <= 0) throw new BlobError(500, `short write: wrote ${offset} of ${buf.length} bytes`);
    offset += bytesWritten;
  }
}

export class Blobs {
  readonly dir: string;

  constructor(dataRoot: string) {
    this.dir = join(dataRoot, "blobs");
    mkdirSync(this.dir, { recursive: true });
    // Remove orphaned temp uploads left behind by a prior crash.
    const tmpDir = join(this.dir, ".tmp");
    try {
      for (const f of readdirSync(tmpDir)) rmSync(join(tmpDir, f), { force: true });
    } catch {
      /* .tmp does not exist yet */
    }
  }

  path(sha: string): string {
    if (!SHA.test(sha)) throw new Error(`not a sha256: ${sha}`);
    return join(this.dir, sha.slice(0, 2), sha);
  }

  has(sha: string): boolean {
    return this.size(sha) !== null;
  }

  size(sha: string): number | null {
    try {
      const s = statSync(this.path(sha));
      return s.isFile() ? s.size : null;
    } catch {
      return null;
    }
  }

  /**
   * Mark an existing blob as recently used (its mtime is what retention GC looks at) so a client
   * that found it with HEAD or a deduplicated PUT can still reference it from a later task.
   */
  touch(sha: string): boolean {
    if (!this.has(sha)) return false;
    try {
      const now = new Date();
      utimesSync(this.path(sha), now, now);
    } catch {
      /* best-effort */
    }
    return true;
  }

  read(sha: string): Buffer {
    return readFileSync(this.path(sha));
  }

  stream(sha: string): ReadStream {
    return createReadStream(this.path(sha));
  }

  /** Store bytes synchronously (used by internal producers like sd PNG outputs). */
  put(bytes: Buffer, expected?: string): string {
    const sha = sha256(bytes);
    if (expected !== undefined && expected !== sha) throw new BlobError(400, `content hash is ${sha}, not ${expected}`);
    const path = this.path(sha);
    if (this.size(sha) === bytes.length && this.touch(sha)) return sha;
    mkdirSync(dirname(path), { recursive: true });
    const tmp = `${path}.${randomBytes(6).toString("hex")}.tmp`;
    let fd: number | null = null;
    try {
      fd = openSync(tmp, "w");
      writeAllSync(fd, bytes);
      fsyncSync(fd);
      closeSync(fd);
      fd = null;
      renameSync(tmp, path);
    } catch (e) {
      if (fd !== null) try { closeSync(fd); } catch {}
      rmSync(tmp, { force: true });
      throw e;
    }
    const dfd = openSync(dirname(path), "r");
    try {
      fsyncSync(dfd);
    } finally {
      closeSync(dfd);
    }
    return sha;
  }

  /**
   * Stream bytes to a temp file while hashing incrementally, checking size limit and optional
   * disk floor, fsyncing, and atomically publishing without buffering the whole blob in RAM.
   */
  async putStream(
    source: AsyncIterable<Buffer | Uint8Array>,
    opts: { expected?: string; limit: number; diskFloorMiB?: number },
  ): Promise<{ sha: string; bytes: number }> {
    if (opts.diskFloorMiB !== undefined) {
      const free = statfsSync(this.dir);
      const freeMiB = (free.bavail * free.bsize) / 2 ** 20;
      if (freeMiB < opts.diskFloorMiB) {
        throw new BlobError(503, `${Math.round(freeMiB)} MiB free under ${this.dir}, below ${opts.diskFloorMiB} MiB floor`);
      }
    }
    const tmpDir = join(this.dir, ".tmp");
    await mkdir(tmpDir, { recursive: true });
    const tmp = join(tmpDir, `${randomBytes(12).toString("hex")}.tmp`);
    const hash = createHash("sha256");
    let bytes = 0;
    const fh = await open(tmp, "w");
    let closed = false;
    try {
      for await (const raw of source) {
        const chunk = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
        bytes += chunk.length;
        if (bytes > opts.limit) {
          throw new BlobError(413, `blob larger than ${opts.limit} bytes`);
        }
        hash.update(chunk);
        if (chunk.length > 0) await writeAllAsync(fh, chunk);
      }
      await fh.sync();
      await fh.close();
      closed = true;

      const sha = hash.digest("hex");
      if (opts.expected !== undefined && opts.expected !== sha) {
        throw new BlobError(400, `content hash is ${sha}, not ${opts.expected}`);
      }
      const target = this.path(sha);
      let existingValid = false;
      try {
        const st = await stat(target);
        if (st.isFile() && st.size === bytes) {
          const now = new Date();
          await utimes(target, now, now);
          existingValid = true;
        }
      } catch {
        // Missing or removed concurrently by GC: publish our complete temp file below.
        existingValid = false;
      }
      if (existingValid) {
        await unlink(tmp).catch(() => {});
        return { sha, bytes };
      }
      const parent = dirname(target);
      await mkdir(parent, { recursive: true });
      await rename(tmp, target);
      const dfh = await open(parent, "r");
      try {
        await dfh.sync();
      } finally {
        await dfh.close();
      }
      return { sha, bytes };
    } catch (e) {
      if (!closed) await fh.close().catch(() => {});
      await unlink(tmp).catch(() => {});
      throw e;
    }
  }
}
