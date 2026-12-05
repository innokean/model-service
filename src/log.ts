import { appendFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

/** Structured JSONL log under <dataRoot>/logs/service.jsonl, plus stderr summary for errors. */
export type Log = (event: string, data?: Record<string, unknown>) => void;

export function createLog(dataRoot: string, opts: { stderr?: boolean } = {}): Log {
  const dir = join(dataRoot, "logs");
  mkdirSync(dir, { recursive: true });
  const file = join(dir, "service.jsonl");
  const writeStderr = opts.stderr ?? true;
  return (event, data = {}) => {
    const line = JSON.stringify({ at: new Date().toISOString(), event, ...data });
    try {
      appendFileSync(file, line + "\n");
    } catch {
      /* Disk full should not crash the logging path. */
    }
    if (writeStderr) process.stderr.write(`${line}\n`);
  };
}

export const noopLog: Log = () => {};
