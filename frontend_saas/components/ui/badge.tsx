import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold transition-colors",
  {
    variants: {
      variant: {
        default: "border-cyan-500/30 bg-cyan-500/15 text-cyan-300",
        emerald: "border-emerald-500/30 bg-emerald-500/15 text-emerald-300",
        amber: "border-amber-500/30 bg-amber-500/15 text-amber-300",
        rose: "border-rose-500/30 bg-rose-500/15 text-rose-300",
        violet: "border-violet-500/30 bg-violet-500/15 text-violet-300",
        secondary: "border-slate-700 bg-slate-800 text-slate-300",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
