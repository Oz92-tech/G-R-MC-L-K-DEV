export interface DetailMetricCardProps {
  icon: string;
  title: string;
  subtitle: string;
  code: string;
  badgeText: string;
  badgeTone: "emerald" | "amber" | "coral" | "indigo";
  tags: string[];
  progressLabel: string;
  progressPct: number;
  progressRight: string;
  progressColor?: string;
  metrics: [
    { label: string; value: string },
    { label: string; value: string },
    { label: string; value: string },
  ];
  actionLabel?: string;
  onAction?: () => void;
}

/** Catalox Product-Card Anatomy adapted for Spatial Regions (Tables, Aisles, Checkouts, IoT Sensors). */
export function DetailMetricCard({
  icon,
  title,
  subtitle,
  code,
  badgeText,
  badgeTone,
  tags,
  progressLabel,
  progressPct,
  progressRight,
  progressColor,
  metrics,
  actionLabel,
  onAction,
}: DetailMetricCardProps) {
  const barColor =
    progressColor ||
    (badgeTone === "coral"
      ? "#EF4444"
      : badgeTone === "amber"
      ? "#D97706"
      : badgeTone === "indigo"
      ? "#4B5882"
      : "#10B981");

  return (
    <div class="surface-card interactive" style={{ padding: "15px 16px" }}>
      {/* Top Header Row */}
      <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: "10px" }}>
        <div style={{ display: "flex", gap: "11px", minWidth: 0 }}>
          <div
            style={{
              width: "46px",
              height: "46px",
              borderRadius: "11px",
              background: "#F8FAFC",
              border: "1px solid #EAECEF",
              display: "grid",
              placeItems: "center",
              fontSize: "20px",
              flexShrink: 0,
            }}
          >
            {icon}
          </div>
          <div style={{ minWidth: 0 }}>
            <div
              style={{
                fontWeight: 700,
                fontSize: "14px",
                color: "#111827",
                whiteSpace: "nowrap",
                overflow: "hidden",
                textOverflow: "ellipsis",
              }}
            >
              {title}
            </div>
            <div style={{ fontSize: "12px", color: "#6B7280" }}>{subtitle}</div>
            <div class="mono-code" style={{ fontSize: "10.5px", color: "#9CA3AF", marginTop: "2px" }}>
              {code}
            </div>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: "6px" }}>
          {actionLabel && onAction ? (
            <button class="btn btn-sm btn-primary" onClick={onAction}>
              {actionLabel}
            </button>
          ) : null}
          <span class={`status-pill ${badgeTone}`}>{badgeText}</span>
        </div>
      </div>

      {/* Metadata Tag Chips */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "5px", marginTop: "11px" }}>
        {tags.map((t) => (
          <span key={t} class="tag-chip">
            {t}
          </span>
        ))}
      </div>

      {/* Progress Bar Row */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "9px",
          marginTop: "11px",
          fontSize: "11px",
        }}
      >
        <span style={{ color: "#6B7280", fontWeight: 500 }}>{progressLabel}</span>
        <div class="progress-track">
          <div
            class="progress-fill"
            style={{ width: `${Math.min(100, Math.max(4, progressPct))}%`, background: barColor }}
          />
        </div>
        <span class="tabular-nums" style={{ color: "#111827", fontWeight: 600 }}>
          {progressRight}
        </span>
      </div>

      {/* 3-Column Divided Metric Footer */}
      <div class="metric-footer-3">
        {metrics.map((m) => (
          <div key={m.label} class="metric-col">
            <span class="metric-label">{m.label}</span>
            <span class="metric-val tabular-nums">{m.value}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
