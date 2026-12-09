export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

export type ModeType = "market" | "cafe";
export type ZoneType = "table" | "exclusion" | "market";
export type DoorDirection = "left" | "right";
export type RfDetrVariant = "nano" | "small" | "medium";
export type HudMode = "clean" | "debug";
export type TrackingAnchor = "head" | "body";

export interface AnalyticsSettings {
  rfdetr_variant: RfDetrVariant;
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
  hud_mode: HudMode;
  tracking_anchor: TrackingAnchor;
  dynamic_queue_enabled: boolean;
  queue_distance_norm: number;
  checkout_anchor: [number, number] | null;
  telegram_enabled?: boolean;
  telegram_bot_token?: string;
  telegram_chat_id?: string;
}

export interface DynamicQueueSummary {
  enabled: boolean;
  mode: "anchor_chain" | "auto_dbscan" | "disabled" | string;
  peak_queue_length: number;
  avg_queue_length: number;
  current_queue_length: number;
  avg_wait_sec: number;
  max_wait_sec: number;
  abandoned_count: number;
  checkout_anchor: [number, number] | null;
  queue_distance_norm: number;
  alerts_triggered: number;
  recommended_open_checkouts?: number;
  bottleneck_alert?: boolean;
  bottleneck_message?: string;
  active_chains_norm?: [number, number][][];
}

export interface CameraSettingsResponse {
  camera_id: string;
  settings: AnalyticsSettings;
}

export interface DoorLineConfig {
  enabled: boolean;
  name: string;
  start: [number, number];
  end: [number, number];
  in_direction: DoorDirection;
  color_hex: string;
}

export interface DoorCounterMetric {
  enabled: boolean;
  name: string;
  entries: number;
  exits: number;
  net_inside: number;
}

export interface ZoneConfig {
  id: string;
  name: string;
  category: string;
  zone_type: ZoneType;
  color_hex: string;
  capacity_alert: number;
  polygon: [number, number][];
}

export interface CameraSummary {
  camera_id: string;
  name: string;
  mode: ModeType;
  unique_visitors: number;
  peak_occupancy: number;
  avg_dwell_sec: number;
  updated_at: string;
}

export interface ZoneMetric {
  id: string;
  name: string;
  category: string;
  zone_type?: ZoneType;
  color_hex: string;
  unique_visitors: number;
  peak_occupancy: number;
  avg_occupancy: number;
  avg_dwell_sec: number;
  max_dwell_sec: number;
  polygon?: [number, number][];
}

export interface NextFreeTableInfo {
  table_id: string;
  name: string;
  status: "empty" | "occupied" | "needs_cleaning";
  eta_sec: number;
  eta_label: string;
  reason: string;
}

export interface CafeTableMetric {
  table_id: string;
  name: string;
  status: "empty" | "occupied" | "needs_cleaning";
  current_customers: number;
  occupant_count: number;
  customer_count: number;
  avg_dwell_sec: number;
  turnover_count: number;
  current_session_sec?: number;
  current_session_formatted?: string;
  waiter_wait_sec?: number;
  needs_service?: boolean;
  service_visited?: boolean;
  occupancy_pct?: number;
  eta_sec?: number;
  eta_label?: string;
  heat_pct?: number;
  polygon?: [number, number][];
}

export interface QueueZoneMetric {
  zone_id: string;
  name: string;
  total_visitors: number;
  engaged_visitors: number;
  transit_visitors: number;
  engagement_rate_pct: number;
  avg_wait_sec: number;
  max_wait_sec: number;
  abandoned_count: number;
  abandonment_rate_pct: number;
  wait_alert_triggered: boolean;
}

export interface QueueAnalytics {
  total_abandoned: number;
  avg_wait_sec: number;
  total_engaged: number;
  total_transit: number;
  engagement_rate_pct: number;
  zones: QueueZoneMetric[];
}

export interface CustomerSessionMetric {
  track_id: number;
  label: string;
  zone_name: string;
  dwell_sec: number;
  dwell_formatted: string;
  status: "oturuyor" | "ayrildi" | string;
}

export interface CafeAnalytics {
  enabled: boolean;
  customer_count: number;
  excluded_count: number;
  tables_total: number;
  tables_occupied: number;
  tables_empty: number;
  tables_needs_cleaning?: number;
  tables_needs_service?: number;
  table_occupancy_pct?: number;
  turnovers_per_hour?: number;
  seat_hours_used?: number;
  revpash_try?: number | null;
  queue_analytics?: QueueAnalytics | null;
  total_turnovers: number;
  tables: CafeTableMetric[];
  customer_sessions: CustomerSessionMetric[];
  next_free_table?: NextFreeTableInfo | null;
}

export interface AlertItem {
  severity: "high" | "medium" | "info" | string;
  category: string;
  title: string;
  detail: string;
  timestamp_label: string;
}

export interface CameraDetail {
  camera_id: string;
  name: string;
  mode: ModeType;
  pos_source: "csv" | "mock";
  source_video: string;
  annotated_video: string;
  heatmap_image: string;
  kvkk_anonymized: boolean;
  updated_at: string;
  video_meta: {
    width: number;
    height: number;
    fps: number;
    source_frames: number;
    processed_frames: number;
    duration_sec: number;
    model: string;
    device?: string;
    filtered_non_humans?: number;
  };
  kpis: {
    unique_visitors: number;
    peak_occupancy: number;
    avg_dwell_sec: number;
    hottest_zone: string;
    peak_hour: string;
    conversion_rate_pct: number;
    door_entries?: number;
    door_exits?: number;
    net_inside?: number;
    excluded_count?: number;
  };
  door_counter?: DoorCounterMetric | null;
  zones: ZoneMetric[];
  timeline: {
    sec: number;
    label: string;
    total_people: number;
    zones: Record<string, number>;
  }[];
  hourly_projection: {
    hour: string;
    visitors: number;
    orders: number;
    avg_dwell_sec: number;
    revenue_try: number;
    recommended_staff?: number;
  }[];
  consumption_ranking: {
    zone_id: string;
    zone_name: string;
    category: string;
    cv_visitors: number;
    cv_avg_dwell_sec: number;
    daily_projected_visitors: number;
    estimated_units_sold: number;
    conversion_rate_pct: number;
    estimated_revenue_try: number;
    top_products: string[];
  }[];
  funnel: {
    store_entry: number;
    zone_engaged: number;
    checkout_reached: number;
    purchased: number;
    conversion_rate_pct: number;
    peak_hour: string;
    peak_hour_visitors: number;
  };
  detected_items: { label: string; frame_hits: number }[];
  cafe_analytics?: CafeAnalytics | null;
  dynamic_queue?: DynamicQueueSummary;
  auto_discover_summary?: string;
  alerts: AlertItem[];
}

export interface CameraZonesResponse {
  camera_id: string;
  name: string;
  mode: ModeType;
  zones: ZoneConfig[];
  door_line: DoorLineConfig | null;
}

export interface AutoDiscoverResponse {
  camera_id: string;
  mode: ModeType;
  zones: ZoneConfig[];
  door_line: DoorLineConfig | null;
  checkout_anchor: [number, number] | null;
  stats: Record<string, number>;
  summary: string;
}

export interface PosUploadItem {
  upload_id: number;
  filename: string;
  camera_id: string | null;
  rows_ingested: number;
  total_revenue_try: number;
  total_units: number;
  date_start: string;
  date_end: string;
  uploaded_at: string;
}

export interface PosSummary {
  source: "csv" | "mock";
  total_orders: number;
  total_units: number;
  total_revenue_try: number;
  avg_basket_try: number;
  hourly_sales: { hour: string; orders: number; units: number; revenue_try: number }[];
  top_products: { product: string; category: string; units: number; revenue_try: number }[];
  category_breakdown: {
    category: string;
    units: number;
    orders: number;
    revenue_try: number;
    share_pct: number;
  }[];
}

export interface ZoneConversionMetric {
  zone_id: string;
  zone_name: string;
  category: string;
  cv_visitors: number;
  cv_avg_dwell_sec: number;
  daily_projected_visitors?: number;
  estimated_units_sold: number;
  conversion_rate_pct: number;
  estimated_revenue_try: number;
  top_products?: string[];
  pos_units_sold?: number;
  pos_revenue_try?: number;
}

export interface CombinedReport {
  camera_id: string;
  pos_source: "csv" | "mock";
  kpis: Record<string, number | string>;
  hourly_fusion: {
    hour: string;
    visitors: number;
    orders: number;
    units: number;
    avg_dwell_sec: number;
    revenue_try: number;
  }[];
  zone_conversion: ZoneConversionMetric[];
  funnel: Record<string, number | string>;
  insights: string[];
  cafe_analytics?: CafeAnalytics | null;
}

export interface LiveStatus {
  running: boolean;
  camera_id: string | null;
  camera_name: string | null;
  source: string | null;
  mode: ModeType;
  device: string;
  processed_frames: number;
  current_people: number;
  unique_visitors: number;
  door_entries: number;
  door_exits: number;
  net_inside: number;
  excluded_count: number;
  tables_occupied: number;
  tables_total: number;
  tables_needs_cleaning?: number;
  tables_needs_service?: number;
  queue_abandoned?: number;
  filtered_non_humans: number;
  elapsed_sec: number;
  last_error: string | null;
  eod_csv_url: string | null;
  // V4 live auto-calibration & telemetry fields (optional, backend may omit)
  buffer_frames?: number;
  calibrated?: boolean;
  calibration_summary?: string;
  live_tables_occupied?: number;
  live_tables_total?: number;
  live_queue_count?: number;
  live_queue_avg_wait_sec?: number;
  live_queue_mode?: string;
}

export interface LiveAutoCalibrateResponse {
  calibrated: boolean;
  camera_id: string;
  mode: ModeType;
  buffer_frames: number;
  zones: ZoneConfig[];
  door_line: DoorLineConfig | null;
  checkout_anchor: [number, number] | null;
  stats: Record<string, number>;
  summary: string;
}

async function parseError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((d: { msg?: string }) => d.msg || JSON.stringify(d)).join(" | ");
    }
    return JSON.stringify(body);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

export async function fetchCameras(): Promise<CameraSummary[]> {
  const res = await fetch(`${API_BASE}/api/v1/cameras`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseError(res));
  const data = await res.json();
  return data.cameras || [];
}

export async function fetchCameraDetail(cameraId: string): Promise<CameraDetail> {
  const res = await fetch(`${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchCameraZones(cameraId: string): Promise<CameraZonesResponse> {
  const res = await fetch(`${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/zones`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function saveCameraZones(
  cameraId: string,
  zones: ZoneConfig[],
  mode?: ModeType,
  doorLine?: DoorLineConfig | null
): Promise<CameraZonesResponse> {
  const body: Record<string, unknown> = { zones };
  if (mode) body.mode = mode;
  if (doorLine !== undefined) body.door_line = doorLine;

  const res = await fetch(`${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/zones`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function resetCameraZones(cameraId: string): Promise<CameraZonesResponse> {
  const res = await fetch(
    `${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/zones/reset`,
    { method: "POST" }
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function autoDiscoverCameraZones(
  cameraId: string,
  mode?: ModeType
): Promise<AutoDiscoverResponse> {
  const res = await fetch(
    `${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/auto-discover`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(mode ? { mode } : {}),
    }
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function reanalyzeCamera(
  cameraId: string,
  payload?: { mode?: ModeType }
): Promise<CameraDetail> {
  const res = await fetch(
    `${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/reanalyze`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    }
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function analyzeUploadedVideo(
  formData: FormData,
  options?: { autoDiscover?: boolean }
): Promise<CameraDetail> {
  if (options?.autoDiscover !== undefined) {
    formData.set("auto_discover", String(Boolean(options.autoDiscover)));
  }
  const res = await fetch(`${API_BASE}/api/v1/analyze`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchPosUploads(): Promise<PosUploadItem[]> {
  const res = await fetch(`${API_BASE}/api/v1/pos/uploads`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseError(res));
  const data = await res.json();
  return data.uploads || [];
}

export async function fetchPosSummary(cameraId?: string): Promise<PosSummary> {
  const qs = cameraId ? `?camera_id=${encodeURIComponent(cameraId)}` : "";
  const res = await fetch(`${API_BASE}/api/v1/pos/summary${qs}`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchCombinedReport(cameraId?: string): Promise<CombinedReport> {
  const qs = cameraId ? `?camera_id=${encodeURIComponent(cameraId)}` : "";
  const res = await fetch(`${API_BASE}/api/v1/reports/combined${qs}`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadPosCsv(file: File, cameraId?: string) {
  const form = new FormData();
  form.append("file", file);
  if (cameraId) form.append("camera_id", cameraId);
  const res = await fetch(`${API_BASE}/api/v1/pos/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchLiveStatus(): Promise<LiveStatus> {
  const res = await fetch(`${API_BASE}/api/v1/live/status`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function autoCalibrateLiveStream(
  params?: { mode?: ModeType; persist?: boolean }
): Promise<LiveAutoCalibrateResponse> {
  const res = await fetch(`${API_BASE}/api/v1/live/auto-calibrate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      mode: params?.mode ?? null,
      persist: params?.persist ?? true,
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchCameraSettings(cameraId: string): Promise<CameraSettingsResponse> {
  const res = await fetch(`${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/settings`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function saveCameraSettings(
  cameraId: string,
  settings: AnalyticsSettings
): Promise<CameraSettingsResponse> {
  const res = await fetch(`${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/settings`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(settings),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function markTableCleaned(
  cameraId: string,
  tableId: string
): Promise<{ camera_id: string; table_id: string; status: string; live_updated: boolean }> {
  const res = await fetch(
    `${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/tables/${encodeURIComponent(tableId)}/clean`,
    { method: "POST" }
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export function mediaUrl(path: string, cacheBust?: number): string {
  const base = path.startsWith("http") ? path : `${API_BASE}${path}`;
  return cacheBust ? `${base}?t=${cacheBust}` : base;
}

export function snapshotUrl(cameraId: string, cacheBust?: number): string {
  const base = `${API_BASE}/api/v1/cameras/${encodeURIComponent(cameraId)}/snapshot`;
  return cacheBust ? `${base}?t=${cacheBust}` : base;
}
