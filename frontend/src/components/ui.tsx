"use client";

import { useI18n } from "@/lib/i18n";
import type { ReactNode } from "react";
import type { MeetingRow, MeetingStatus } from "@/lib/types";

export function Panel({
  title,
  children,
  actions,
  className = "",
}: {
  title?: string;
  children: ReactNode;
  actions?: ReactNode;
  className?: string;
}) {
  const { t } = useI18n();
  return (
    <section
      className={`surface min-w-0 rounded-2xl border border-line bg-panel p-5 md:p-6 ${className}`}
    >
      {(title || actions) && (
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          {title && (
            <h2 className="text-sm font-semibold tracking-tight text-ink">
              {t(title)}
            </h2>
          )}
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

const STATUS_STYLES: Record<MeetingStatus, string> = {
  scheduled: "bg-indigo-50 text-indigo-800 border-indigo-200",
  ready: "bg-amber-50 text-amber-800 border-amber-200",
  live: "bg-red-50 text-red-800 border-red-200",
  paused: "bg-amber-50 text-amber-800 border-amber-200",
  cancelled: "bg-gray-100 text-gray-700 border-gray-200",
  ended: "bg-emerald-50 text-emerald-800 border-emerald-200",
};

export function StatusBadge({ status }: { status: MeetingStatus }) {
  const { t } = useI18n();
  return (
    <span
      className={`inline-flex items-center shrink-0 rounded-full border px-2.5 py-1 text-[0.68rem] font-semibold ${
        STATUS_STYLES[status] ?? STATUS_STYLES.ready
      }`}
    >
      {t(status)}
    </span>
  );
}

export function Button({
  children,
  variant = "primary",
  className = "",
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary" | "danger";
}) {
  const { t } = useI18n();
  const styles = {
    primary: "bg-accent text-accent-ink border-accent hover:brightness-110",
    secondary: "bg-panel text-accent border-line hover:bg-accent-soft",
    danger: "bg-panel text-warn border-red-300 hover:bg-red-50",
  }[variant];
  return (
    <button
      {...props}
      className={`inline-flex items-center justify-center gap-2 rounded-lg border px-4 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-45 ${styles} ${className}`}
    >
      {typeof children === "string" ? t(children.trim()) : children}
    </button>
  );
}

export function Field({
  label,
  children,
  hint,
  group = false,
}: {
  label: string;
  children: ReactNode;
  hint?: string;
  /** True when the content is a *set* of controls (a list of checkboxes)
   *  rather than one input. A <label> may only label a single control —
   *  wrapping several breaks click-to-focus and misleads screen readers,
   *  which announce the group's caption as the name of the first checkbox.
   *  A fieldset/legend is the correct grouping element. */
  group?: boolean;
}) {
  const { t } = useI18n();
  const caption = (
    <span className="text-[0.72rem] font-medium text-muted">{t(label)}</span>
  );
  const note = hint && (
    <span className="text-[0.72rem] text-muted">{t(hint)}</span>
  );

  if (group) {
    return (
      <fieldset className="flex min-w-0 flex-1 flex-col gap-1 border-0 p-0">
        <legend className="mb-1 p-0">{caption}</legend>
        {children}
        {note}
      </fieldset>
    );
  }

  return (
    <label className="flex min-w-0 flex-1 flex-col gap-1">
      {caption}
      {children}
      {note}
    </label>
  );
}

export const inputClass =
  "w-full rounded-lg border border-line bg-panel px-3 py-2.5 text-sm text-ink outline-none transition focus:border-accent focus:ring-3 focus:ring-accent/10";

/** Direction for a string that may be Arabic, English, or both. */
export function dirOf(text: string | undefined | null): "rtl" | "ltr" {
  if (!text) return "ltr";
  const ar = (text.match(/[؀-ۿ]/g) ?? []).length;
  const la = (text.match(/[A-Za-z]/g) ?? []).length;
  return ar > la ? "rtl" : "ltr";
}

export function formatWhen(
  m: Pick<MeetingRow, "scheduled_start" | "scheduled_end">,
  locale?: string,
): string {
  if (m.scheduled_start == null) return "No fixed time · ad hoc";
  const start = new Date(m.scheduled_start * 1000);
  let out = start.toLocaleString(locale, {
    weekday: "short",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
  if (m.scheduled_end) {
    out +=
      " – " +
      new Date(m.scheduled_end * 1000).toLocaleTimeString(locale, {
        hour: "2-digit",
        minute: "2-digit",
      });
  }
  return out;
}

export function EmptyState({ children }: { children: ReactNode }) {
  const { t } = useI18n();
  return (
    <p className="rounded-xl border border-dashed border-line bg-canvas/60 px-5 py-8 text-center text-sm leading-6 text-muted">
      {typeof children === "string" ? t(children.trim()) : children}
    </p>
  );
}
