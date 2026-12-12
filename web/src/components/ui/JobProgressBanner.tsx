import type { AnalysisJobStatus } from "../../api/client";
import { fmt2, fmtTime } from "../../utils/format";

interface JobProgressBannerProps {
  job: AnalysisJobStatus;
  onCancel: () => void;
  cancelling?: boolean;
}

/** Real-time Backend Progress Bar + Elapsed / Estimated Total / Remaining ETA + Zero-Trace Cancel. */
export function JobProgressBanner({ job, onCancel, cancelling = false }: JobProgressBannerProps) {
  const pct = Math.min(100, Math.max(0, job.progress_pct));
  const isRunning = job.status === "running";

  return (
    <div
      style={{
        padding: "12px 14px",
        borderRadius: "10px",
        background: "var(--bg-subtle)",
        border: "1.5px solid var(--border-subtle)",
        display: "flex",
        flexDirection: "column",
        gap: "8px",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span class={`status-pill ${isRunning ? "indigo" : job.status === "completed" ? "emerald" : "coral"}`}>
            {isRunning
              ? `İşleniyor · %${fmt2(pct)}`
              : job.status === "completed"
              ? "Tamamlandı (%100)"
              : job.status === "cancelled"
              ? "İptal Edildi"
              : "Hata"}
          </span>
          <span class="mono-code" style={{ fontSize: "11.5px", fontWeight: 600, color: "#111827" }}>
            {job.current_frame} / {job.total_frames || "?"} kare
          </span>
        </div>

        {isRunning && (
          <button
            type="button"
            class="btn btn-sm btn-danger-soft"
            disabled={cancelling}
            onClick={onCancel}
          >
            {cancelling ? "İptal Ediliyor..." : "✕ İptal Et"}
          </button>
        )}
      </div>

      {/* Real Progress Bar */}
      <div style={{ height: "8px", borderRadius: "99px", background: "#DCE3EE", overflow: "hidden" }}>
        <div
          style={{
            width: `${pct}%`,
            height: "100%",
            borderRadius: "99px",
            background: job.status === "cancelled" || job.status === "failed" ? "#EF4444" : "#4B5882",
            transition: "width 0.25s linear",
          }}
        />
      </div>

      {/* Real Timing & ETA Readout */}
      <div
        class="mono-code"
        style={{
          display: "flex",
          justifyContent: "space-between",
          flexWrap: "wrap",
          gap: "8px",
          fontSize: "11px",
          color: "var(--text-secondary)",
        }}
      >
        <span>Geçen: <strong>{fmtTime(job.elapsed_sec)}</strong></span>
        <span>
          Tahmini Toplam:{" "}
          <strong>{job.current_frame >= 2 ? fmtTime(job.estimated_total_sec) : "Hesaplanıyor..."}</strong>
        </span>
        <span>
          Kalan:{" "}
          <strong>{job.current_frame >= 2 ? `~${fmtTime(job.remaining_sec)}` : "Hesaplanıyor..."}</strong>
        </span>
      </div>
    </div>
  );
}
