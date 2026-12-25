// JSON shapes of the Enif management API (mirrors the Rust types in crates/*).

export type Role = 'viewer' | 'operator' | 'admin'
export type KeyScope = 'inference' | Role
export type Backend = 'auto' | 'cuda' | 'vulkan' | 'rocm' | 'metal' | 'cpu'
export type KvQuant = 'f16' | 'q8_0' | 'q4_0'
export type SplitMode = 'layer' | 'row' | 'none'
export type RopeScaling = 'none' | 'linear' | 'yarn'
export type MoeOffloadMode = 'auto' | 'off' | 'all_cpu' | 'first_n_layers'
export type MoeDirectIo = 'auto' | 'force_on' | 'force_off'
export type FitLevel = 'full_gpu' | 'partial_offload' | 'nvme_streaming' | 'too_large' | 'unknown'

export interface GpuInfo {
  index: number
  name: string
  vendor: 'nvidia' | 'amd' | 'intel' | 'apple' | 'unknown'
  vram_total_bytes: number
  vram_used_bytes: number
  vram_free_bytes: number
  is_integrated: boolean
  is_unified_memory: boolean
  supported_backends: Backend[]
  details?: GpuDetails
}

/** Driver readings and hardware facts; every field may be missing. */
export interface GpuDetails {
  cuda_uuid?: string | null
  utilization_percent?: number | null
  temperature_c?: number | null
  power_draw_watts?: number | null
  power_limit_watts?: number | null
  fan_percent?: number | null
  core_clock_mhz?: number | null
  core_clock_max_mhz?: number | null
  memory_clock_mhz?: number | null
  memory_clock_max_mhz?: number | null
  pcie_gen?: number | null
  pcie_gen_max?: number | null
  pcie_width?: number | null
  pcie_width_max?: number | null
  driver_version?: string | null
  firmware_version?: string | null
  compute_capability?: string | null
  pci_bus_id?: string | null
  performance_state?: string | null
  cores?: number | null
}

export interface CpuDetails {
  vendor?: string | null
  frequency_mhz?: number | null
  base_frequency_mhz?: number | null
  max_frequency_mhz?: number | null
  temperature_c?: number | null
  sockets?: number | null
  numa_nodes?: number | null
  l2_cache_bytes?: number | null
  l3_cache_bytes?: number | null
  swap_total_bytes?: number | null
  swap_used_bytes?: number | null
  load_avg_1m?: number | null
  load_avg_5m?: number | null
  load_avg_15m?: number | null
  uptime_seconds?: number | null
  os_version?: string | null
  kernel_version?: string | null
  features?: string[]
}

export interface Hardware {
  os: string
  arch: string
  cpu_brand: string
  cpu_physical_cores: number
  cpu_logical_cores: number
  cpu_usage_percent: number
  cpu_details?: CpuDetails
  ram_total_bytes: number
  ram_used_bytes: number
  ram_available_bytes: number
  gpus: GpuInfo[]
  recommended_backend: Backend
}

export type ModelEngine = 'llama_cpp' | 'whisper_cpp' | 'stable_diffusion_cpp' | 'onnx' | 'mlx'

export type HfSearchFormat = 'gguf' | 'safetensors'

export type MlxDistributedBackend = 'auto' | 'ring' | 'jaccl' | 'jaccl_ring' | 'mpi'
export type MlxParallelStrategy = 'pipeline' | 'tensor'

export interface MlxDistributedConfig {
  enabled: boolean
  backend: MlxDistributedBackend
  strategy: MlxParallelStrategy
  hosts: string[]
  hostfile?: string | null
}

export type RuntimeChannel = 'official' | 'enif_fork'

export interface RuntimeCapabilities {
  moe_pin: boolean
}

export interface RuntimeBinary {
  engine?: ModelEngine
  path: string
  library_path?: string | null
  backend: Backend
  source: 'custom' | 'managed' | 'system_path' | 'built_in'
  version: string | null
  channel?: RuntimeChannel | null
  capabilities?: RuntimeCapabilities
}

export interface RuntimeInstallStatus {
  active: boolean
  engine?: ModelEngine
  backend: Backend | null
  downloaded: number
  total: number
  message: string
  error: string | null
}

export interface GgufMetadata {
  architecture: string | null
  name: string | null
  block_count: number | null
  context_length: number | null
  expert_count: number | null
  expert_used_count: number | null
  parameter_count: number | null
  is_embedding_model: boolean
  is_rerank_model?: boolean
  supports_vision: boolean
  /** Text-to-speech model: its projector generates audio. */
  generates_audio?: boolean
}

export interface SdModelComponents {
  vae_path: string | null
  clip_l_path: string | null
  clip_g_path: string | null
  t5xxl_path: string | null
  llm_path: string | null
  total_bytes: number
}

export interface LocalModel {
  id: string
  display_name: string
  path: string
  total_bytes: number
  modified_at: string | null
  quant: string | null
  metadata: GgufMetadata | null
  mmproj_path: string | null
  draft_path?: string | null
  variant_of?: string | null
  source_repo: string | null
  engine?: ModelEngine
  sd_components?: SdModelComponents | null
  onnx?: OnnxSpeechModel | null
}

export type OnnxTask = 'speech' | 'transcription'

/** ONNX speech or transcription model for the managed ONNX Runtime engine. */
export interface OnnxSpeechModel {
  family: string
  task?: OnnxTask
  voices: string[]
  sample_rate: number
  accent: boolean
  g2p_path?: string | null
  vocoder_path?: string | null
  phonemizer_dir?: string | null
  config_path?: string | null
  decoder_path?: string | null
  preprocessor_path?: string | null
  vocab_path?: string | null
  multilingual?: boolean | null
}

export interface LoadPreset {
  cuda_device?: string | null
  gpu_layers: number | null
  context_length: number
  flash_attention: boolean
  kv_cache_k: KvQuant
  kv_cache_v: KvQuant
  batch_size: number
  ubatch_size: number
  threads: number | null
  mmap: boolean
  mlock: boolean
  rope_scaling: RopeScaling
  rope_freq_base: number | null
  rope_freq_scale: number | null
  split_mode: SplitMode
  tensor_split: string | null
  embeddings: boolean
  reranking?: boolean
  keep_loaded?: boolean
  load_on_startup?: boolean
  whisper_language?: string | null
  sd_offload_to_cpu?: boolean
  sd_vae_tiling?: boolean
  sd_steps?: number | null
  sd_cfg_scale?: number | null
  parallel_slots: number | null
  kv_unified?: boolean
  speculative?: 'off' | 'mtp'
  spec_draft_max?: number | null
  temperature?: number | null
  top_p?: number | null
  top_k?: number | null
  min_p?: number | null
  presence_penalty?: number | null
  repeat_penalty?: number | null
  context_warning_above?: number | null
  cache_reuse?: number | null
  prompt_cache_ram_mib?: number | null
  moe_offload: MoeOffloadMode
  moe_cpu_layers: number | null
  moe_cache_mib: number | null
  moe_cache_cpu_share: number | null
  moe_direct_io: MoeDirectIo
  moe_pin_mib?: number | null
  moe_pin_warmup?: number | null
  moe_expert_stats?: boolean
  mlx_kv_bits?: number | null
  mlx_kv_group_size?: number | null
  mlx_cache_limit_mib?: number | null
  mlx_adapter_path?: string | null
  mlx_draft_model?: string | null
  mlx_prompt_cache_size?: number | null
  mlx_prompt_cache_bytes_mib?: number | null
  mlx_trust_remote_code?: boolean
  mlx_chat_template?: string | null
  mlx_distributed?: MlxDistributedConfig | null
  rpc_servers?: string[]
  distributed_vram_mib?: number | null
  extra_args: string[]
}

export type MoeAction = 'none' | 'all_cpu' | { first_n_layers: number }

export interface MoePlan {
  is_moe: boolean
  action: MoeAction
  cache_mib: number
  pin_mib?: number
  estimated_vram_bytes: number
  host_expert_bytes: number
}

export type SlotStatus = 'loading' | 'ready' | 'unloading' | { error: string }

export type TunePhase = 'running' | 'done' | 'stopped' | 'failed'

export interface TuneTrial {
  preset: LoadPreset
  baseline: boolean
  running: boolean
  moe_action: MoeAction | null
  moe_cache_mib: number | null
  moe_pin_mib?: number | null
  prefill_tps: number | null
  decode_tps: number | null
  prompt_tokens: number | null
  error: string | null
}

export interface TuneStatus {
  model_id: string
  engine?: ModelEngine
  phase: TunePhase
  stop_reason: 'cancelled' | 'other_requests' | null
  error: string | null
  /** Why the model could not be put back after the run. */
  restore_error?: string | null
  started_at: string
  finished_at: string | null
  planned: number
  trials: TuneTrial[]
  best_balanced: number | null
  best_replies: number | null
  best_long_prompts: number | null
}

/** A setting Enif adjusted on its own when it started the model. */
export type LaunchNote =
  | 'mtp_off_experts_in_ram'
  | 'mtp_limited_experts_in_ram'
  | 'more_cache_checkpoints'
  | 'moe_pin_unsupported'
  | 'moe_pin_warmup'

export interface Slot {
  slot_id: string
  model_id: string
  display_name: string
  port: number
  pid: number | null
  engine?: ModelEngine
  backend: Backend
  preset: LoadPreset
  moe_plan: MoePlan | null
  launch_notes?: LaunchNote[]
  estimated_vram_bytes: number
  vram_breakdown?: { weights_bytes: number; kv_cache_bytes: number; compute_bytes: number } | null
  measured_vram_bytes?: number | null
  status: SlotStatus
  loaded_at: string
  last_used_at: string
  requests_served: number
  recent_logs: string[]
}

export type ModelPhase = 'loading' | 'ready' | 'draining' | 'unloading'

export interface Placement {
  reason: string
  device: string | null
  measured: Record<string, number>
  profile: { peak_bytes: number; load_ms: number; latency_ms: number; tokens_per_sec: number | null; requests: number }
  recoveries: number
  health: string | null
}

export interface SchedulerSnapshot {
  models: { model_id: string; phase: ModelPhase; in_flight: number; vram_bytes: number; pinned?: boolean; cpu_only?: boolean; placement?: Placement }[]
  queue: { model_id: string; waiting_ms: number; position?: number; estimated_wait_ms?: number | null; client?: string | null }[]
  vram_budget_bytes: number | null
  max_loaded_models: number
}

export interface RequestLog {
  previous_targets?: string[]
  id: string
  timestamp: string
  method: string
  path: string
  model: string
  status: number
  streaming: boolean
  duration_ms: number
  ttft_ms: number | null
  queue_ms: number | null
  prompt_tokens: number | null
  completion_tokens: number | null
  tokens_per_sec: number | null
  request_preview: string
  response_preview: string
  error: string | null
  node?: string | null
}

export type DownloadStatus =
  | 'queued'
  | 'downloading'
  | 'paused'
  | 'verifying'
  | 'completed'
  | 'cancelled'
  | { failed: string }

export interface Download {
  id: string
  repo_id: string
  display_name: string
  quant: string | null
  downloaded_bytes: number
  total_bytes: number
  speed_bytes_per_sec: number
  status: DownloadStatus
  started_at: string
}

export interface HfRepoFile {
  repo_id: string
  display_name: string
  quant: string | null
  total_bytes: number
  part_count: number
  is_mmproj: boolean
  is_draft: boolean
  is_auxiliary: boolean
}

export interface HfRepo {
  id: string
  author: string
  downloads: number
  likes: number
  trending_score: number | null
  last_modified: string | null
  created_at: string | null
  tags: string[]
  gated: boolean
  files: HfRepoFile[]
  files_error: boolean
  safetensors_total_bytes?: number | null
  safetensors_count?: number | null
}

export type HfRepoSearchResult = HfRepo

export interface HfOption {
  repo_id: string
  display_name: string
  quant: string | null
  total_bytes: number
  parts: { rfilename: string; size: number; sha256: string | null; source_repo?: string | null }[]
  is_mmproj: boolean
  is_draft: boolean
  is_auxiliary: boolean
}

export interface GatewayStatus {
  running: boolean
  endpoint: string | null
  error: string | null
}

export type ConversionKind = 'quantize_gguf' | 'safetensors_to_gguf' | 'safetensors_to_mlx'
export type QuantRecipe = 'fit_server' | 'standard' | 'smart_moe_dynamic' | 'custom'
export type SafetensorsOutType = 'q8_0' | 'bf16' | 'f16' | 'f32'

export type SafetensorsSource =
  | { type: 'hugging_face'; repo_id: string; revision?: string | null }
  | { type: 'local_dir'; path: string }

export interface ImatrixConfig {
  enabled: boolean
  calibration_text?: string | null
  calibration_file?: string | null
  chunks?: number | null
  ctx_size?: number | null
}

export interface TensorTypeOverride {
  pattern: string
  quant_type: string
}

export interface MlxQuantConfig {
  bits: number
  group_size: number
  dtype?: string | null
}

export interface QuantPlanEstimate {
  recommended_quant: string
  recipe: QuantRecipe
  estimated_output_bytes: number
  estimated_peak_scratch_bytes: number
  available_disk_bytes: number | null
  disk_space_ok: boolean
  estimated_fit: FitLevel
  source_is_lossy: boolean
  warnings: string[]
  tensor_type_rules: TensorTypeOverride[]
}

export interface HfSafetensorsRepoInfo {
  repo_id: string
  revision?: string
  files: { rfilename: string; size: number; sha256: string | null }[]
  total_bytes: number
  safetensors_count: number
  has_config: boolean
  has_tokenizer: boolean
}

export type ConverterToolKind = 'gguf_converter' | 'mlx_converter'

export interface ConverterToolStatus {
  kind: ConverterToolKind
  supported: boolean
  unsupported_reason: string | null
  installed: boolean
  version: string | null
  python_path: string | null
  script_path: string | null
  uv_path: string | null
}

export interface ConverterToolsStatus {
  llama_quantize: string | null
  llama_imatrix: string | null
  gguf_converter: ConverterToolStatus
  mlx_converter: ConverterToolStatus
}

export interface ConverterInstallStatus {
  active: boolean
  kind: ConverterToolKind | null
  downloaded: number
  total: number
  message: string
  error: string | null
}

export type ConvertPhase =
  | 'queued'
  | 'downloading'
  | 'converting'
  | 'imatrix'
  | 'quantizing'
  | 'verifying'
  | 'done'
  | 'cancelled'
  | 'failed'

export interface ConvertJobStatus {
  id: string
  kind: ConversionKind
  source_label: string
  target_label: string
  phase: ConvertPhase
  progress: number
  step_label: string
  output_path: string | null
  output_bytes: number | null
  started_at: string
  finished_at: string | null
  error: string | null
  logs: string[]
}

export interface ConvertRequest {
  kind: ConversionKind
  model_id?: string | null
  source?: SafetensorsSource | null
  out_type?: SafetensorsOutType
  quantize_after?: boolean
  recipe?: QuantRecipe
  quant?: string | null
  tensor_type_rules?: TensorTypeOverride[]
  imatrix?: ImatrixConfig
  mlx?: MlxQuantConfig
  threads?: number | null
  allow_requantize?: boolean
  delete_source?: boolean
  keep_intermediate?: boolean
  keep_source_download?: boolean
  output_name?: string | null
}

export interface Snapshot {
  version: string
  gateway: GatewayStatus
  hardware: Hardware
  runtime: RuntimeBinary | null
  runtimes?: Partial<Record<ModelEngine, RuntimeBinary>>
  runtime_install: RuntimeInstallStatus
  converter_tools?: ConverterToolsStatus
  converter_install?: ConverterInstallStatus
  convert?: ConvertJobStatus | null
  models: LocalModel[]
  slots: Slot[]
  scheduler: SchedulerSnapshot
  logs: RequestLog[]
  downloads: Download[]
  cluster: ClusterView
}

export type NodeHealth = 'online' | 'offline' | 'unauthorized' | 'disabled' | 'pending'

export interface NodeModel {
  id: string
  display_name: string
  total_bytes: number
  estimated_vram_bytes: number
}

export interface ClusterNode {
  name: string
  url: string
  enabled: boolean
  health: NodeHealth
  error: string | null
  latency_ms: number | null
  last_seen: string | null
  hardware: Hardware | null
  slots: Slot[]
  scheduler: SchedulerSnapshot
  models: NodeModel[]
  forwarding: number
  converter_tools?: ConverterToolsStatus | null
}

export type NodeView = ClusterNode

export interface ClusterConfig {
  accept_replicas: boolean
  enabled: boolean
  serve_locally: boolean
  allow_worker_registration?: boolean
}

export interface ClusterView {
  accept_replicas: boolean
  replicate: Record<string, string[]>
  transfers: Record<string, string>
  enabled: boolean
  serve_locally: boolean
  allow_worker_registration?: boolean
  nodes: ClusterNode[]
}

export interface PublicUser {
  id: string
  username: string
  display_name: string | null
  email: string | null
  role: Role
  disabled: boolean
  has_password: boolean
  sso_linked: boolean
  created_at: string
  last_login_at: string | null
}

export type AuthSource = 'session' | 'api_key' | 'legacy_key' | 'proxy' | 'local_trust'

export interface Me {
  user: PublicUser | null
  username: string
  role: Role | null
  source: AuthSource
  csrf_token: string | null
}

export interface AuthStatus {
  setup_required: boolean
  setup_requires_token: boolean
  local_login: boolean
  oidc: { name: string } | null
  proxy: boolean
  me: Me | null
  version: string
}

export interface OidcConfig {
  enabled: boolean
  display_name: string
  issuer_url: string
  client_id: string
  scopes: string[]
  username_claim: string
  groups_claim: string
  allowed_groups: string[]
  admin_groups: string[]
  operator_groups: string[]
  auto_create_users: boolean
  default_role: Role
}

export interface ProxyAuthConfig {
  enabled: boolean
  user_header: string
  email_header: string
  groups_header: string
  admin_groups: string[]
  operator_groups: string[]
  auto_create_users: boolean
  default_role: Role
}

export interface AppConfig {
  models_dir: string
  extra_model_dirs: string[]
  runtime_dir: string
  custom_llama_server_path: string | null
  custom_whisper_server_path?: string | null
  custom_sd_server_path?: string | null
  custom_onnx_runtime_path?: string | null
  runtime_channel?: RuntimeChannel
  runtime_build?: string | null
  backend_preference: Backend
  server: {
    host: string
    port: number
    cors_enabled: boolean
    jit_load: boolean
    auto_recovery: boolean
    predictive_loading: boolean
    automatic_health_checks: boolean
    idle_ttl_secs: number
    max_loaded_models: number
    auto_start_server: boolean
    vram_aware_scheduling: boolean
    reserve_mib_per_gpu?: number
    queue_timeout_secs: number
    max_queue_length: number
    max_queue_per_client?: number | null
  }
  default_preset: LoadPreset
  model_presets: Record<string, LoadPreset>
  web: {
    enabled: boolean
    public_url: string | null
    trust_proxy_headers: boolean
    trusted_proxies: string[]
    session_ttl_hours: number
  }
  auth: {
    local_login: boolean
    require_api_key: boolean
    oidc: OidcConfig
    proxy: ProxyAuthConfig
  }
  [key: string]: unknown
}

export interface ConfigView {
  config: AppConfig
  secrets: { hf_token: boolean; api_key: boolean; oidc_client_secret: boolean }
  inference_auth_required: boolean
}

export interface StateResponse {
  snapshot: Snapshot
  config: ConfigView
  me: Me
}

export interface ApiKeyInfo {
  id: string
  name: string
  display: string
  scope: KeyScope
  created_by: string | null
  created_at: string
  expires_at: string | null
  rate_limit_rpm?: number | null
  rate_limit_tpm?: number | null
  allowed_models?: string[]
  last_used_at?: string | null
}

export interface KeyLimitsPatch {
  rate_limit_rpm?: number | null
  rate_limit_tpm?: number | null
  allowed_models?: string[]
}

export interface VramEstimate {
  weights_bytes: number
  kv_cache_bytes: number
  compute_overhead_bytes: number
  total_required_bytes: number
  available_vram_bytes: number
  fit: FitLevel
  recommended_gpu_layers: number | null
  total_layers: number | null
  moe_plan: MoePlan | null
  distributed_nodes?: number
  local_vram_required_bytes?: number | null
}

export type ProviderKind = 'open_ai' | 'anthropic' | 'gemini'

export interface ProviderModel {
  id: string
  input_price_per_mtok?: number | null
  output_price_per_mtok?: number | null
  cached_price_per_mtok?: number | null
  context_length?: number | null
}

export interface ProviderView {
  name: string
  kind: ProviderKind
  base_url: string
  has_key: boolean
  enabled: boolean
  models: ProviderModel[]
  headers: string[]
}

export type ReasoningEffort = 'none' | 'minimal' | 'low' | 'medium' | 'high'

export interface RouteRequestSettings {
  override_client?: boolean
  reasoning_effort?: ReasoningEffort | null
  temperature?: number | null
  top_p?: number | null
  max_tokens?: number | null
}

export type RouteCondition =
  | { type: 'long_context'; min_tokens: number }
  | { type: 'tools' }
  | { type: 'images' }
  | { type: 'reasoning'; effort?: ReasoningEffort | null }

export interface RouteRule {
  when: RouteCondition
  and?: RouteCondition[]
  targets: string[]
  settings?: RouteRequestSettings
}

export interface RoutePreset {
  name: string
  description: string
  aliases: string[]
  targets: string[]
  settings?: RouteRequestSettings
  rules: RouteRule[]
  enabled: boolean
}

export type StatsRange = '24h' | '7d' | '30d' | '90d'

export interface StatsTotals {
  images: number
  audio_seconds: number
  audio_rtf: number | null
  fallbacks: number
  requests: number
  errors: number
  error_rate: number
  prompt_tokens: number
  completion_tokens: number
  cost_usd: number
  latency_p50_ms: number | null
  latency_p95_ms: number | null
  latency_p99_ms: number | null
  ttft_p50_ms: number | null
  ttft_p95_ms: number | null
  avg_tokens_per_sec: number | null
  avg_queue_ms: number | null
  queued_requests: number
  cached_tokens: number
  cache_write_tokens: number
  cache_hit_rate: number | null
  avg_prefill_tokens_per_sec: number | null
}

export interface StatsBreakdown extends StatsTotals {
  key: string
}

export interface GpuSeriesPoint {
  start: string
  samples: number
  avg_utilization_percent: number | null
  peak_utilization_percent: number | null
  avg_vram_used_bytes: number
  peak_vram_used_bytes: number
  avg_temperature_c: number | null
  peak_temperature_c: number | null
  avg_power_watts: number | null
  peak_power_watts: number | null
}

export interface GpuStats {
  index: number
  name: string
  vram_total_bytes: number
  samples: number
  avg_utilization_percent: number | null
  peak_utilization_percent: number | null
  avg_vram_used_bytes: number
  peak_vram_used_bytes: number
  avg_temperature_c: number | null
  peak_temperature_c: number | null
  avg_power_watts: number | null
  peak_power_watts: number | null
  series: GpuSeriesPoint[]
  recent?: GpuSeriesPoint[]
}

export interface StatsReport {
  range: StatsRange
  from: string
  to: string
  step_hours: number
  totals: StatsTotals
  series: {
    start: string
    requests: number
    errors: number
    prompt_tokens: number
    completion_tokens: number
    cost_usd: number
    cached_tokens: number
    latency_p95_ms: number | null
  }[]
  by_model: StatsBreakdown[]
  by_client: StatsBreakdown[]
  by_route: StatsBreakdown[]
  by_preset: StatsBreakdown[]
  by_endpoint: StatsBreakdown[]
  by_status: StatsBreakdown[]
  failures: { timestamp: string; model: string; client: string; route: string; endpoint: string; status: number; error: string }[]
  gpus?: GpuStats[]
}

export type ControlEvent =
  | { type: 'gateway'; data: GatewayStatus }
  | { type: 'hardware'; data: Hardware }
  | { type: 'runtime'; data: RuntimeBinary | null }
  | { type: 'runtimes'; data: Partial<Record<ModelEngine, RuntimeBinary>> }
  | { type: 'runtime_install'; data: RuntimeInstallStatus }
  | { type: 'converter_tools'; data: ConverterToolsStatus }
  | { type: 'converter_install'; data: ConverterInstallStatus }
  | { type: 'convert'; data: ConvertJobStatus }
  | { type: 'models'; data: LocalModel[] }
  | { type: 'slots'; data: Slot[] }
  | { type: 'scheduler'; data: SchedulerSnapshot }
  | { type: 'model_load_finished'; data: { model_id: string; error: string | null } }
  | { type: 'logs'; data: RequestLog[] }
  | { type: 'downloads'; data: Download[] }
  | { type: 'cluster'; data: ClusterView }
  | { type: 'config_changed'; data?: undefined }
  | { type: 'toast'; data: { message: string; is_error: boolean } }
