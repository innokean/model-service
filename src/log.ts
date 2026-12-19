import { createWriteStream, mkdirSync, renameSync, statSync } from "node:fs";
import { join } from "node:path";

/** Structured JSONL log under <dataRoot>/logs/service.jsonl (rotated at startup if > 10 MiB), plus stderr summary. */
export type Log = ((event: string, data?: Record<string, unknown>) => void) & {
  flush?: () => Promise<void>;
};

const MAX_LOG_BYTES = 10 * 1024 * 1024;

export function createLog(dataRoot: string, opts: { stderr?: boolean } = {}): Log {
  const dir = join(dataRoot, "logs");
  mkdirSync(dir, { recursive: true });
  const file = join(dir, "service.jsonl");
  try {
    if (statSync(file).size > MAX_LOG_BYTES) {
      renameSync(file, `${file}.1`);
    }
  } catch {
    /* file does not exist yet */
  }
  const stream = createWriteStream(file, { flags: "a" });
  let sinkErrorLogged = false;
  stream.on("error", (err) => {
    if (!sinkErrorLogged) {
      sinkErrorLogged = true;
      process.stderr.write(`log sink error (${file}): ${err.message}\n`);
    }
  });
  const writeStderr = opts.stderr ?? true;
  const log: Log = (event, data = {}) => {
    const line = JSON.stringify({ at: new Date().toISOString(), event, ...data });
    try {
      if (!stream.destroyed && !stream.writableEnded) stream.write(`${line}\n`);
    } catch {
      /* ignore */
    }
    if (writeStderr) process.stderr.write(`${line}\n`);
  };
  log.flush = () =>
    new Promise<void>((resolve) => {
      if (stream.destroyed || stream.writableEnded) return resolve();
      const timer = setTimeout(resolve, 500);
      stream.end(() => {
        clearTimeout(timer);
        resolve();
      });
    });
  return log;
}

export const noopLog: Log = () => {};
