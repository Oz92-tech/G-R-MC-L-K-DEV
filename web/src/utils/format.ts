/** Strict numeric formatters: max 2 decimal places across the entire UI. */

export function fmt2(val: number | null | undefined, fallback = "0"): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return fallback;
  const rounded = Math.round(val * 100) / 100;
  return rounded.toLocaleString("tr-TR", {
    minimumFractionDigits: 0,
    maximumFractionDigits: 2,
  });
}

export function fmtTry(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "₺0";
  const rounded = Math.round(val * 100) / 100;
  return `₺${rounded.toLocaleString("tr-TR", {
    minimumFractionDigits: 0,
    maximumFractionDigits: 2,
  })}`;
}

export function fmtTime(sec: number): string {
  const safe = Math.max(0, Math.floor(Number.isFinite(sec) ? sec : 0));
  const h = Math.floor(safe / 3600);
  const m = Math.floor((safe % 3600) / 60);
  const s = safe % 60;
  if (h > 0) {
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
