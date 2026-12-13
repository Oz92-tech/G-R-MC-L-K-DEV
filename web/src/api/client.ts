/** Typed REST + WebSocket API Client for Retail Vision AI v2 (Rust Engine). */

export type BusinessProfile = "cafe" | "market";
export type RegionKind = "table" | "aisle" | "exclusion";
export type TableStatus = "empty" | "occupied" | "needs_cleaning";

export interface HealthInfo {
  status: string;
  engine: string;
  process_ram_mb: number;
  onnx_loaded: boolean;
  model_label: string;
  cameras_ready: number;
  pos_records: number;
  sensor_packets: number;
  power_watts: number;
  fps_per_watt: number;
}

export interface CameraListItem {
  camera_id: string;
  camera_name: string;
  profile: BusinessProfile;
  source_type: string;
  unique_visitors: number;
  current_occupancy: number;
  peak_occupancy: number;
  avg_dwell_sec: number;
  updated_at: string;
}

export interface RegionConfig {
  id: string;
  name: string;
  category: string;
  kind: RegionKind;
  color_hex: string;
  capacity_alert: number;
  polygon: [number, number][];
  sensor_node_id?: string | null;
}

export interface DoorLineConfig {
  enabled: boolean;
  name: string;
  start: [number, number];
  end: [number, number];
  in_direction: string;
  color_hex: string;
}

export interface AnalyticsSettings {
  conf_threshold: number;
  service_wait_alert_sec: number;
  min_session_for_clean_sec: number;
  occupy_debounce_sec: number;
  vacate_debounce_sec: number;
  expected_table_dwell_sec: number;
  queue_wait_alert_sec: number;
  queue_abandon_min_sec: number;
  browse_min_sec: number;
  browse_max_speed_norm: number;
  tracking_anchor: "head" | "body";
  dynamic_queue_enabled: boolean;
  queue_distance_norm: number;
  checkout_anchor: [number, number] | null;
  homography_quad?: [number, number][] | null;
  pose_enabled?: boolean;
  sahi_enabled?: boolean;
  sensor_fusion_enabled: boolean;
  analysis_fps?: number;
  long_video_samples?: number;
  video_scan_mode?: "fast" | "full" | "balanced" | string;
}

export interface StoredLayout {
  camera_id: string;
  camera_name: string;
  profile: BusinessProfile;
  regions: RegionConfig[];
  door_line: DoorLineConfig | null;
  settings: AnalyticsSettings;
}

export interface TableMetric {
  table_id: string;
  name: string;
  status: TableStatus;
  current_customers: number;
  customer_count: number;
  turnover_count: number;
  current_session_sec: number;
  waiter_wait_sec: number;
  needs_service: boolean;
  avg_dwell_sec: number;
  occupancy_pct: number;
  heat_score: number;
  sensor_load_grams: number | null;
  waiter_call_active: boolean;
  led_color: string;
}

export interface CafeSummary {
  tables_total: number;
  tables_empty: number;
  tables_occupied: number;
  tables_needs_cleaning: number;
  tables_needs_service: number;
  table_occupancy_pct: number;
  total_turnovers: number;
  customer_count: number;
  excluded_count: number;
  revpash_try: number | null;
  next_free_table: {
    table_id: string;
    name: string;
    status: TableStatus;
    eta_sec: number;
    eta_label: string;
    reason: string;
  } | null;
  tables: TableMetric[];
}

export interface MarketSummary {
  dynamic_queue: {
    enabled: boolean;
    mode: string;
    current_queue_length: number;
    peak_queue_length: number;
    avg_queue_length: number;
    avg_wait_sec: number;
    max_wait_sec: number;
    abandoned_count: number;
    recommended_open_checkouts: number;
    bottleneck_alert: boolean;
    bottleneck_message: string;
    checkout_anchor: [number, number] | null;
    active_chains_norm: [number, number][][];
  };
  aisles: {
    region_id: string;
    name: string;
    category: string;
    total_visitors: number;
    engaged_visitors: number;
    transit_visitors: number;
    engagement_rate_pct: number;
    avg_dwell_sec: number;
  }[];
}

export interface TimelinePoint {
  sec: number;
  label: string;
  total_people: number;
  queue_len: number;
  tables_occupied?: number;
  door_entries?: number;
  door_exits?: number;
  seated_count?: number;
  standing_count?: number;
  region_counts?: Record<string, number>;
  table_states?: Record<string, TableStatus>;
  footpoints?: [number, number][];
  head_boxes?: [number, number, number, number][];
  queue_chains?: [number, number][][];
}

export interface SpatialSnapshot {
  camera_id: string;
  camera_name: string;
  profile: BusinessProfile;
  source_type: string;
  has_source_video: boolean;
  source_video: string;
  video_url?: string | null;
  heatmap_url: string;
  snapshot_url: string;
  kvkk_anonymized: boolean;
  model_label: string;
  processed_frames: number;
  effective_fps: number;
  unique_visitors: number;
  current_occupancy: number;
  peak_occupancy: number;
  avg_dwell_sec: number;
  hottest_region: string;
  pos_source: string;
  door_counter: {
    enabled: boolean;
    name: string;
    camera_entries: number;
    camera_exits: number;
    sensor_tof_entries: number;
    sensor_tof_exits: number;
    fused_entries: number;
    fused_exits: number;
    net_inside: number;
  };
  regions: {
    id: string;
    name: string;
    category: string;
    kind: RegionKind;
    color_hex: string;
    current_occupancy: number;
    unique_visitors: number;
    peak_occupancy: number;
    avg_dwell_sec: number;
    polygon: [number, number][];
  }[];
  timeline: TimelinePoint[];
  cafe: CafeSummary | null;
  market: MarketSummary | null;
  alerts: {
    severity: string;
    category: string;
    title: string;
    detail: string;
    timestamp_label: string;
  }[];
  updated_at: string;
}

export interface SensorHubSnapshot {
  mqtt_configured: boolean;
  mqtt_connected: boolean;
  broker_endpoint: string | null;
  packets_received: number;
  actions_dispatched: number;
  nodes: {
    node_id: string;
    node_kind: string;
    target_id: string;
    online: boolean;
    summary: string;
    led_color: string | null;
    updated_at: string;
  }[];
  env_power: {
    co2_ppm: number;
    temperature_c: number;
    humidity_pct: number;
    air_quality_status: string;
    bus_voltage_v: number;
    current_ma: number;
    power_watts: number;
    fps_per_watt: number;
  };
  recent_actions: Record<string, unknown>[];
}

export interface AnalysisJobStatus {
  job_id: string;
  camera_id: string;
  camera_name: string;
  status: "running" | "completed" | "cancelled" | "failed";
  current_frame: number;
  total_frames: number;
  progress_pct: number;
  elapsed_sec: number;
  estimated_total_sec: number;
  remaining_sec: number;
  error?: string | null;
}

export interface PosSummaryReport {
  source: "csv" | "none" | "demo";
  total_orders: number;
  total_units: number;
  total_revenue_try: number;
  avg_basket_try: number;
  active_hours: number;
  hourly_sales: {
    hour: string;
    visitors: number;
    orders: number;
    units: number;
    revenue_try: number;
    recommended_staff: number;
  }[];
  top_products: { product: string; category: string; units: number; revenue_try: number }[];
  category_breakdown: {
    category: string;
    orders: number;
    units: number;
    revenue_try: number;
    share_pct: number;
  }[];
}

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  health: () => reqJson<HealthInfo>("/api/v1/health"),
  listCameras: async () => (await reqJson<{ cameras: CameraListItem[] }>("/api/v1/cameras")).cameras,
  getCamera: (id: string, demoMode = false) =>
    reqJson<SpatialSnapshot>(`/api/v1/cameras/${encodeURIComponent(id)}?demo_mode=${demoMode}`),
  deleteCamera: (id: string) =>
    reqJson<{ deleted: boolean; camera_id: string }>(`/api/v1/cameras/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  seedDemo: (profile: BusinessProfile) =>
    reqJson<SpatialSnapshot>("/api/v1/cameras/demo-seed", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile }),
    }),
  getLayout: (id: string) => reqJson<StoredLayout>(`/api/v1/cameras/${encodeURIComponent(id)}/layout`),
  saveLayout: (
    id: string,
    payload: { profile: BusinessProfile; regions: RegionConfig[]; door_line: DoorLineConfig | null }
  ) =>
    reqJson<StoredLayout>(`/api/v1/cameras/${encodeURIComponent(id)}/layout`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getSettings: (id: string) =>
    reqJson<AnalyticsSettings>(`/api/v1/cameras/${encodeURIComponent(id)}/settings`),
  saveSettings: (id: string, settings: AnalyticsSettings) =>
    reqJson<AnalyticsSettings>(`/api/v1/cameras/${encodeURIComponent(id)}/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings),
    }),
  cleanTable: (camId: string, tableId: string) =>
    reqJson(`/api/v1/cameras/${encodeURIComponent(camId)}/tables/${encodeURIComponent(tableId)}/clean`, {
      method: "POST",
    }),
  reanalyze: (camId: string) =>
    reqJson<SpatialSnapshot>(`/api/v1/cameras/${encodeURIComponent(camId)}/reanalyze`, {
      method: "POST",
    }),
  startReanalyze: (camId: string) =>
    reqJson<AnalysisJobStatus>(`/api/v1/cameras/${encodeURIComponent(camId)}/reanalyze/start`, {
      method: "POST",
    }),
  uploadVideo: (form: FormData) =>
    reqJson<SpatialSnapshot>("/api/v1/analyze", { method: "POST", body: form }),
  analyzeImage: (form: FormData) =>
    reqJson<SpatialSnapshot>("/api/v1/analyze-image", { method: "POST", body: form }),
  startAnalyzeUpload: (form: FormData) =>
    reqJson<AnalysisJobStatus>("/api/v1/analyze/start", { method: "POST", body: form }),
  getJob: (jobId: string) =>
    reqJson<AnalysisJobStatus>(`/api/v1/jobs/${encodeURIComponent(jobId)}`),
  cancelJob: (jobId: string) =>
    reqJson<AnalysisJobStatus>(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),
  detectKvkkHeads: async (blob: Blob): Promise<[number, number, number, number][]> => {
    const res = await fetch("/api/v1/kvkk/detect-heads", {
      method: "POST",
      headers: { "Content-Type": "image/jpeg" },
      body: blob,
    });
    if (!res.ok) return [];
    const data = await res.json();
    return data.head_boxes || [];
  },
  listRawVideos: async () =>
    (await reqJson<{ videos: string[] }>("/api/v1/live/raw-videos")).videos,
  liveStatus: () =>
    reqJson<{ running: boolean; camera_id: string | null; profile: BusinessProfile; inference_ms: number }>(
      "/api/v1/live/status"
    ),
  startLive: (payload: {
    camera_id?: string;
    source: string;
    camera_name: string;
    profile: BusinessProfile;
    sample_fps: number;
  }) =>
    reqJson<{ running: boolean; camera_id: string }>("/api/v1/live/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  stopLive: () => reqJson("/api/v1/live/stop", { method: "POST" }),
  sensorsStatus: () => reqJson<SensorHubSnapshot>("/api/v1/sensors/status"),
  ingestSensor: (packet: Record<string, unknown>) =>
    reqJson<SensorHubSnapshot>("/api/v1/sensors/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(packet),
    }),
  posSummary: (cameraId?: string, demoMode = false) => {
    const p = new URLSearchParams();
    if (cameraId) p.set("camera_id", cameraId);
    if (demoMode) p.set("demo_mode", "true");
    return reqJson<PosSummaryReport>(`/api/v1/pos/summary?${p.toString()}`);
  },
  uploadPosCsv: (file: File, cameraId?: string) => {
    const f = new FormData();
    f.append("file", file);
    if (cameraId) f.append("camera_id", cameraId);
    return reqJson<{ filename: string; rows_ingested: number; total_revenue_try: number }>(
      "/api/v1/pos/upload",
      { method: "POST", body: f }
    );
  },
};
