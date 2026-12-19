import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ProcRecord } from "./engines/proc.ts";

/**
 * SQLite state store (WAL, synchronous=FULL): tracks running engine process records (for orphan
 * reaping across crashes) and durable async tasks with idempotency keys.
 */

export type TaskState = "accepted" | "running" | "committed" | "failed" | "cancelled";

export interface EngineRecord extends ProcRecord {
  key: string;
  devices: string[];
}

export interface DurableTaskRow {
  id: string;
  client: string;
  idem: string;
  bodyHash: string;
  body: unknown;
  state: TaskState;
  attempt: number;
  error: string | null;
  result: unknown;
  createdAt: number;
  finishedAt: number | null;
}

export class Store {
  private readonly db: DatabaseSync;

  constructor(dataRoot: string) {
    mkdirSync(dataRoot, { recursive: true });
    this.db = new DatabaseSync(join(dataRoot, "model-service.sqlite"));
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = FULL;
      CREATE TABLE IF NOT EXISTS engines (
        engine_key TEXT PRIMARY KEY,
        devices TEXT NOT NULL,
        name TEXT NOT NULL,
        pid INTEGER NOT NULL,
        start_time TEXT NOT NULL,
        cmd TEXT NOT NULL,
        started_at INTEGER NOT NULL,
        scope_unit TEXT,
        container_runtime TEXT,
        container_name TEXT
      );
      CREATE TABLE IF NOT EXISTS tasks (
        id TEXT PRIMARY KEY,
        client TEXT NOT NULL,
        idem TEXT NOT NULL,
        body_hash TEXT NOT NULL,
        body TEXT NOT NULL,
        state TEXT NOT NULL,
        attempt INTEGER NOT NULL DEFAULT 0,
        error TEXT,
        result TEXT,
        created_at INTEGER NOT NULL,
        finished_at INTEGER,
        UNIQUE (client, idem)
      );
    `);
  }

  putEngine(key: string, devices: string[], r: ProcRecord) {
    this.db
      .prepare(
        `INSERT OR REPLACE INTO engines
         (engine_key, devices, name, pid, start_time, cmd, started_at, scope_unit, container_runtime, container_name)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        key,
        JSON.stringify(devices),
        r.name,
        r.pid,
        r.startTime,
        JSON.stringify(r.cmd),
        r.startedAt,
        r.scopeUnit ?? null,
        r.container?.runtime ?? null,
        r.container?.name ?? null,
      );
  }

  dropEngine(key: string) {
    this.db.prepare("DELETE FROM engines WHERE engine_key = ?").run(key);
  }

  engines(): EngineRecord[] {
    return (this.db.prepare("SELECT * FROM engines").all() as Record<string, unknown>[]).map((r) => ({
      key: String(r.engine_key),
      devices: JSON.parse(String(r.devices)) as string[],
      name: String(r.name),
      pid: Number(r.pid),
      startTime: String(r.start_time),
      cmd: JSON.parse(String(r.cmd)) as string[],
      startedAt: Number(r.started_at),
      ...(r.scope_unit ? { scopeUnit: String(r.scope_unit) } : {}),
      ...(r.container_runtime && r.container_name
        ? { container: { runtime: String(r.container_runtime) as "podman" | "docker", name: String(r.container_name) } }
        : {}),
    }));
  }

  insertTask(t: { id: string; client: string; idem: string; bodyHash: string; body: unknown; createdAt: number }) {
    this.db
      .prepare("INSERT INTO tasks (id, client, idem, body_hash, body, state, attempt, created_at) VALUES (?, ?, ?, ?, ?, 'accepted', 0, ?)")
      .run(t.id, t.client, t.idem, t.bodyHash, JSON.stringify(t.body), t.createdAt);
  }

  private row(r: Record<string, unknown> | undefined): DurableTaskRow | undefined {
    if (!r) return undefined;
    return {
      id: String(r.id),
      client: String(r.client),
      idem: String(r.idem),
      bodyHash: String(r.body_hash),
      body: JSON.parse(String(r.body)),
      state: String(r.state) as TaskState,
      attempt: Number(r.attempt),
      error: r.error == null ? null : String(r.error),
      result: r.result == null ? null : JSON.parse(String(r.result)),
      createdAt: Number(r.created_at),
      finishedAt: r.finished_at == null ? null : Number(r.finished_at),
    };
  }

  task(id: string): DurableTaskRow | undefined {
    return this.row(this.db.prepare("SELECT * FROM tasks WHERE id = ?").get(id) as Record<string, unknown> | undefined);
  }

  taskByKey(client: string, idem: string): DurableTaskRow | undefined {
    return this.row(this.db.prepare("SELECT * FROM tasks WHERE client = ? AND idem = ?").get(client, idem) as Record<string, unknown> | undefined);
  }

  unfinishedTasks(): DurableTaskRow[] {
    return (this.db.prepare("SELECT * FROM tasks WHERE state IN ('accepted', 'running') ORDER BY created_at").all() as Record<string, unknown>[]).map(
      (r) => this.row(r)!,
    );
  }

  beginAttempt(id: string): number {
    this.db.prepare("UPDATE tasks SET state = 'running', attempt = attempt + 1 WHERE id = ?").run(id);
    return this.task(id)!.attempt;
  }

  revertAttempt(id: string): void {
    this.db.prepare("UPDATE tasks SET attempt = MAX(0, attempt - 1) WHERE id = ?").run(id);
  }

  setTask(id: string, state: TaskState, result: unknown, error: string | null = null) {
    const terminal = state !== "accepted" && state !== "running";
    this.db
      .prepare("UPDATE tasks SET state = ?, result = ?, error = ?, finished_at = CASE WHEN ? THEN ? ELSE finished_at END WHERE id = ?")
      .run(state, JSON.stringify(result ?? null), error, terminal ? 1 : 0, Date.now(), id);
  }

  finishedBefore(before: number): DurableTaskRow[] {
    return (this.db.prepare("SELECT * FROM tasks WHERE finished_at IS NOT NULL AND finished_at < ? ORDER BY finished_at").all(before) as Record<string, unknown>[]).map(
      (r) => this.row(r)!,
    );
  }

  deleteTask(id: string) {
    this.db.prepare("DELETE FROM tasks WHERE id = ?").run(id);
  }

  close() {
    this.db.close();
  }
}
