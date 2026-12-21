/**
 * v2 configuration types for model-service (see docs/config-v2.md).
 * Strict separation between reusable recipe templates and host hardware/placement.
 */

export type Cls = "chat" | "interactive" | "batch";
export const CLASS_RANK: Record<Cls, number> = { chat: 0, interactive: 1, batch: 2 };

export interface FileRef {
  source: string;
  revision?: string;
  /** Additional exact files; HF paths are repository-relative, local companions are absolute. */
  companions?: string[];
  /** Readable path below an sd-server category, for otherwise-colliding local models. */
  name?: string;
}

export type ModelRef = string | FileRef;

export interface ResolvedFile {
  path: string;
  source: string;
  repo?: string;
  file?: string;
  revision?: string;
  name?: string;
}

export type IsolationMode = "direct" | "systemd-scope" | "container";

export type DeviceSharing = "exclusive" | "budget";

export type DeviceClaim =
  | { device: string; sharing: "exclusive"; memMiB?: number }
  | { device: string; sharing: "budget"; memMiB: number };

export interface IsolationSpec {
  mode: IsolationMode;
  allowedCpus?: string;
  cpuWeight?: number;
  memoryHighMiB?: number;
  memoryMaxMiB?: number;
  ioWeight?: number;
  /** container mode only */
  container?: {
    runtime: "podman" | "docker";
    image: string;
    network?: "none" | "host" | "bridge";
    gpuPassthrough?: boolean;
    extraArgs?: string[];
  };
}

export interface DeviceSpec {
  id: string;
  kind: "gpu" | "cpu";
  /** gpu: index or nvidia-smi UUID; empty for cpu. */
  uuid: string;
  /** "exclusive" (1 engine at a time, default) or "budget" (co-resident engines up to capacityMiB). */
  sharing: DeviceSharing;
  /** Total allocatable MiB on this device (required for sharing: "budget"; optional on "exclusive"). */
  capacityMiB?: number;
  /** gpu: MiB allowed in use when idle; cpu: MemAvailable floor in MiB. */
  reserveMiB: number;
  /** Enabled entry or runtime started at boot / idle return. */
  home?: string;
  /** Fallback enabled entry or runtime when home fails to start. */
  fallback?: string;
  /**
   * Stop the resident engine (and forget lastChat) after this long with no running or waiting
   * work, leaving the device empty until the next request. 0 = never. Requires no home/fallback.
   */
  idleUnloadMs: number;
  /** cpu: default core list for taskset / AllowedCPUs (e.g. "12-19"). */
  cpus?: string;
  /** cpu: optional cgroup MemoryHigh in MiB. */
  memoryHighMiB?: number;
  /** cpu: optional cgroup MemoryMax in MiB. */
  memoryMaxMiB?: number;
  freedMs: number;
  freeMs: number;
}

export interface ListenSpec {
  host: string;
  port: number;
  extraHosts: string[];
  allowedOrigins: string[];
}

export interface SlotsPersistSpec {
  slot: number;
  skipIfClean: boolean;
}

export interface SlotsSpec {
  count: number;
  window: "shared" | "split";
  sideReserve: number;
  perSlot?: number;
  routing: "none" | "tools-on-0";
  persist: "none" | SlotsPersistSpec;
}

export interface ThinkingSpec {
  budgetTokens: number;
  budgetMessage: string;
}

export type DevicePolicy = "all" | "first-configured";

export interface ExclusivityPolicy {
  /** single-client: one owner for the whole host; per-device: one owner per device; shared: no ownership. */
  mode: "single-client" | "per-device" | "shared";
  onConflict: "reject";
  idleReleaseMs: number;
  exemptClients: string[];
}

export interface SchedulerPolicy {
  holdMs: number;
  holdRemoteMs: number;
  overlapRemotePrewarm: boolean;
  maxStreak: { interactive: number; batch: number };
  chatLingerMs: number;
  idleReturnMs: number;
  pollBackoffMs: number[];
}

export interface TimeoutPolicy {
  chatDeadlineMs: number;
  chatStallMs: number;
  drainTimeoutMs: number;
}

export interface LimitsPolicy {
  maxQueuedTasks: number;
  blobMaxBytes: number;
  maxImagePixels: number;
  retentionDays: number;
  diskFloorMiB: number;
}

export interface PinsPolicy {
  defaultTtlMs: number;
  maxTtlMs: number;
}

export interface PolicySpec {
  exclusivity: ExclusivityPolicy;
  scheduler: SchedulerPolicy;
  timeouts: TimeoutPolicy;
  limits: LimitsPolicy;
  pins: PinsPolicy;
}

export interface SdRuntimeSpec {
  id: string;
  adapter: "sd";
  binary: string;
  binaryPath: string;
  devices: string[];
  deviceClaims: DeviceClaim[];
  devicePolicy: DevicePolicy;
  declaredDevices: string[];
  backend: string;
  modelDir: string;
  upscalersDir?: string;
  args: string[];
  env: Record<string, string>;
  isolation: IsolationSpec;
  readyTimeoutMs: number;
  renderTimeoutMs: number;
}

export interface LlamaRouterRuntimeSpec {
  id: string;
  adapter: "llama-router";
  binary: string;
  binaryPath: string;
  devices: string[];
  deviceClaims: DeviceClaim[];
  devicePolicy: DevicePolicy;
  declaredDevices: string[];
  env: Record<string, string>;
  isolation: IsolationSpec;
  readyTimeoutMs: number;
  loadTimeoutMs: number;
  /** Unload idle unpinned sub-models after this long (0 = disabled). */
  swapIdleUnloadMs: number;
}

export type RuntimeSpec = SdRuntimeSpec | LlamaRouterRuntimeSpec;

export interface SttCapability {
  maxSeconds: number;
}

export interface TtsCapability {
  voices: string[];
  defaultVoice?: string;
  maxChars: number;
  sampleRate: number;
  streaming: boolean;
  request: Record<string, unknown>;
}

export interface CliInputDef {
  kind: "blob" | "string" | "integer" | "number" | "boolean";
  required?: boolean;
  enum?: (string | number | boolean)[];
  default?: string | number | boolean;
}

export interface CliOutputDef {
  kind: "blob" | "json" | "text";
  path: string;
}

export type HttpProtocol = "upstream" | "openai-chat" | "openai-embeddings" | "openai-stt" | "openai-tts" | "openai-images";

/** Operator-facing metadata shared by every enabled entry (recipe `description`/`tags`, enable may override). */
export interface EntryMeta {
  description?: string;
  tags: string[];
}

/** A LoRA adapter declared by a recipe (`loras.<id>`), resolved to its canonical file. */
export interface LoraSpec {
  ref: ModelRef;
  file: ResolvedFile;
  /** sd only: category-relative link id under sdRuntime.modelDir (`loras/...`). */
  modelId?: string;
  /** Default strength when a request names the adapter without one. */
  strength: number;
  description?: string;
}

/** Request-side adapter selection after validation: `[{ id, strength }]` in request order. */
export interface LoraSelection {
  id: string;
  strength: number;
}

export interface EnabledLlama extends EntryMeta {
  id: string;
  recipeId: string;
  adapter: "llama";
  binary: string;
  binaryPath: string;
  name: string;
  devices: string[];
  deviceClaims: DeviceClaim[];
  devicePolicy: DevicePolicy;
  declaredDevices: string[];
  files: Record<string, ResolvedFile>;
  fileRefs: Record<string, ModelRef>;
  model: string;
  mmproj?: string;
  context: number;
  ctxCheckpoints: number;
  slots: SlotsSpec;
  args: string[];
  env: Record<string, string>;
  isolation: IsolationSpec;
  readyTimeoutMs: number;
  input: ("text" | "image")[];
  tools: boolean;
  thinking?: ThinkingSpec;
  /** Started with `--embeddings`: serves /v1/embeddings only, never chat. */
  embeddings: boolean;
  /** Adapters loaded at scale 0 (`--lora-scaled`) and activated per request via `lora`. */
  loras: Record<string, LoraSpec>;
}

export interface EnabledLlamaRouterModel extends EntryMeta {
  id: string;
  recipeId: string;
  adapter: "llama-router-model";
  runtime: string;
  residency: "pinned" | "swap";
  files: Record<string, ResolvedFile>;
  fileRefs: Record<string, ModelRef>;
  model: string;
  mmproj?: string;
  ctxSize: number;
  memMiB?: number;
  /** Extra llama-server flags, written as per-model ini keys in the router preset. */
  args: string[];
  capabilities: {
    chat: boolean;
    embeddings?: boolean;
    stt?: SttCapability;
    tts?: TtsCapability;
  };
  /** Adapters written as `lora-scaled = a:0,b:0` in the router preset and activated per request via `lora`. */
  loras: Record<string, LoraSpec>;
}

export interface EnabledSdRecipe extends EntryMeta {
  id: string;
  recipeId: string;
  adapter: "sd-recipe";
  runtime: string;
  sdRecipe: string;
  files: Record<string, ResolvedFile>;
  fileRefs: Record<string, ModelRef>;
  /** Category-relative model paths under sdRuntime.modelDir. */
  models: Record<string, string>;
  /** Adapters linked under `loras/` and applied per request via `lora`; never part of `models`. */
  loras: Record<string, LoraSpec>;
  sample: Record<string, unknown>;
  limits: { maxPixels: number; maxInputImages: number };
  modes: ("generate" | "edit")[];
  enhancer: { family: "qwen" | "flux3" | "ideogram" | null; default: boolean };
}

export interface EnabledHttp extends EntryMeta {
  id: string;
  recipeId: string;
  adapter: "http";
  binary: string;
  binaryPath: string;
  devices: string[];
  deviceClaims: DeviceClaim[];
  devicePolicy: DevicePolicy;
  declaredDevices: string[];
  files: Record<string, ResolvedFile>;
  fileRefs: Record<string, ModelRef>;
  command: string[];
  env: Record<string, string>;
  isolation: IsolationSpec;
  health: { path: string; expectStatus: number; timeoutMs: number };
  protocols: HttpProtocol[];
  /** Context window in tokens, declared for discovery when the engine's command fixes it. */
  context?: number;
  /** Accepted input modalities; omitted when the recipe does not declare them (unknown). */
  input?: ("text" | "image")[];
  readyTimeoutMs: number;
}

export interface EnabledCli extends EntryMeta {
  id: string;
  recipeId: string;
  adapter: "cli";
  binary: string;
  binaryPath: string;
  devices: string[];
  deviceClaims: DeviceClaim[];
  devicePolicy: DevicePolicy;
  declaredDevices: string[];
  files: Record<string, ResolvedFile>;
  fileRefs: Record<string, ModelRef>;
  inputs: Record<string, CliInputDef>;
  outputs: Record<string, CliOutputDef>;
  command: string[];
  env: Record<string, string>;
  isolation: IsolationSpec;
  timeoutMs: number;
}

export type EnabledEntry =
  | EnabledLlama
  | EnabledLlamaRouterModel
  | EnabledSdRecipe
  | EnabledHttp
  | EnabledCli;

export interface EndpointsSpec {
  openai: {
    chat: Record<string, string>;
    embeddings: Record<string, string>;
    stt: Record<string, string>;
    tts: Record<string, string>;
    images: Record<string, string>;
  };
  upstream: Record<string, string>;
  roles: Record<string, string>;
}

export type OpenAiOperation = keyof EndpointsSpec["openai"];

export interface OperationEntryMap {
  chat: EnabledLlama | EnabledLlamaRouterModel | EnabledHttp;
  embeddings: EnabledLlama | EnabledLlamaRouterModel | EnabledHttp;
  images: EnabledSdRecipe;
  stt: EnabledLlamaRouterModel | EnabledHttp;
  tts: EnabledLlamaRouterModel | EnabledHttp;
}

export interface OperationBinding<Op extends OpenAiOperation = OpenAiOperation> {
  operation: Op;
  id: string;
  target: string;
  entry: OperationEntryMap[Op];
}

export type AvailabilityReasonCode = "entry_unavailable" | "runtime_unavailable";

export interface EntryAvailability {
  available: boolean;
  reason?: string;
  reasonCode?: AvailabilityReasonCode;
}

export interface Requirement extends ResolvedFile {
  selections: string[];
  links: string[];
}

export interface ResolvedConfig {
  schemaVersion: 2;
  configPath: string;
  rootDir: string;
  dataRoot: string;
  modelsDir: string;
  sdRoot: string;
  recipeDirs: string[];
  slots: { dir: string; maxMiB?: number };
  listen: ListenSpec;
  binaries: Record<string, string>;
  /** Resolved executable paths for each declared binary (honoring env overrides and PATH). */
  resolvedBinaries: Record<string, string>;
  isolation: IsolationSpec;
  devices: Record<string, DeviceSpec>;
  policy: PolicySpec;
  runtimes: Record<string, RuntimeSpec>;
  enabled: Record<string, EnabledEntry>;
  endpoints: EndpointsSpec;
}
