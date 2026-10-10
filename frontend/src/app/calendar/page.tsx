"use client";

import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";

import { useI18n } from "@/lib/i18n";
import { api } from "@/lib/api";
import type { MeetingRow } from "@/lib/types";
import { MeetingCard } from "@/components/MeetingCard";
import { Button, EmptyState, Panel } from "@/components/ui";

const CHIP_STYLES: Record<string, string> = {
  scheduled: "bg-indigo-50 text-indigo-800",
  ready: "bg-amber-50 text-amber-800",
  live: "bg-red-50 text-red-800",
  ended: "bg-neutral-100 text-neutral-500",
};

export default function CalendarPage() {
  const router = useRouter();
  const { t, language } = useI18n();
  const today = useMemo(() => {
    const d = new Date();
    d.setHours(0, 0, 0, 0);
    return d;
  }, []);
  const [year, setYear] = useState(today.getFullYear());
  const [month, setMonth] = useState(today.getMonth());
  const [meetings, setMeetings] = useState<MeetingRow[]>([]);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .listMeetings()
      .then(setMeetings)
      .catch(() => setError("load"))
      .finally(() => setLoading(false));
  }, []);

  /** Meetings keyed by local calendar day. Meetings with no fixed time fall
   *  back to when they were created, so they still appear somewhere. */
  const byDay = useMemo(() => {
    const map = new Map<string, MeetingRow[]>();
    for (const m of meetings) {
      const when = new Date((m.scheduled_start ?? m.created_at) * 1000);
      const key = `${when.getFullYear()}-${when.getMonth()}-${when.getDate()}`;
      map.set(key, [...(map.get(key) ?? []), m]);
    }
    for (const list of map.values()) {
      list.sort(
        (a, b) =>
          (a.scheduled_start ?? a.created_at) -
          (b.scheduled_start ?? b.created_at),
      );
    }
    return map;
  }, [meetings]);

  const shift = (delta: number) => {
    let m = month + delta;
    let y = year;
    if (m < 0) {
      m = 11;
      y -= 1;
    }
    if (m > 11) {
      m = 0;
      y += 1;
    }
    setMonth(m);
    setYear(y);
  };

  const cells = useMemo(() => {
    const firstDow = new Date(year, month, 1).getDay();
    const daysInMonth = new Date(year, month + 1, 0).getDate();
    const daysInPrev = new Date(year, month, 0).getDate();
    const out: { date: Date; outside: boolean }[] = [];

    for (let i = firstDow - 1; i >= 0; i--) {
      out.push({
        date: new Date(year, month - 1, daysInPrev - i),
        outside: true,
      });
    }
    for (let d = 1; d <= daysInMonth; d++) {
      out.push({ date: new Date(year, month, d), outside: false });
    }
    while (out.length % 7 !== 0 || out.length < 35) {
      const next = out.length - (firstDow + daysInMonth) + 1;
      out.push({ date: new Date(year, month + 1, next), outside: true });
    }
    return out;
  }, [year, month]);

  const sorted = [...meetings].sort(
    (a, b) =>
      (a.scheduled_start ?? a.created_at) - (b.scheduled_start ?? b.created_at),
  );

  return (
    <>
      <div><p className="eyebrow mb-2">{t("Plan ahead", "خطط مسبقاً")}</p><h1 className="page-heading">{t("Calendar", "التقويم")}</h1><p className="mt-3 text-sm text-muted">{t("A clear view of your meetings and what comes next.", "نظرة واضحة على اجتماعاتك وما ينتظرك.")}</p></div>
      {error && <p role="alert" className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">{t("Calendar could not be loaded. Refresh to try again.", "تعذر تحميل التقويم. حدّث الصفحة للمحاولة مجدداً.")}</p>}
      {loading && <p role="status" className="text-sm text-muted">{t("Loading calendar…", "جار تحميل التقويم…")}</p>}
      <Panel>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="secondary"
            onClick={() => shift(-1)}
            aria-label={t("Previous month", "الشهر السابق")}
          >
            ‹
          </Button>
          <h2 className="min-w-44 text-center text-base font-semibold">
            {new Date(year, month, 1).toLocaleDateString(language, {
              month: "long",
              year: "numeric",
            })}
          </h2>
          <Button
            variant="secondary"
            onClick={() => shift(1)}
            aria-label={t("Next month", "الشهر التالي")}
          >
            ›
          </Button>
          <Button
            variant="secondary"
            onClick={() => {
              setYear(today.getFullYear());
              setMonth(today.getMonth());
            }}
          >
            Today
          </Button>
        </div>
      </Panel>

      <Panel>
        <div className="grid grid-cols-7 gap-px overflow-hidden rounded-lg border border-line bg-line">
          {Array.from({ length: 7 }, (_, i) =>
            new Date(2026, 0, 4 + i).toLocaleDateString(language, {
              weekday: "short",
            }),
          ).map((d) => (
            <div
              key={d}
              className="bg-canvas py-1.5 text-center text-[0.7rem] uppercase tracking-wide text-muted"
            >
              {d}
            </div>
          ))}
          {cells.map(({ date, outside }, i) => {
            const key = `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}`;
            const items = byDay.get(key) ?? [];
            const isToday = date.getTime() === today.getTime();
            return (
              <div
                key={i}
                className={`flex min-h-24 min-w-0 flex-col gap-1 p-1.5 md:min-h-32 md:p-3 ${
                  outside ? "bg-canvas" : "bg-panel"
                }`}
              >
                <span
                  className={`text-xs font-medium ${
                    isToday
                      ? "inline-flex h-5 w-5 items-center justify-center rounded-full bg-accent text-accent-ink"
                      : outside
                        ? "text-muted"
                        : ""
                  }`}
                >
                  {date.getDate()}
                </span>
                {items.slice(0, 3).map((m) => (
                  <button
                    key={m.id}
                    onClick={() => router.push(`/meetings/${m.id}`)}
                    title={`${m.title}${m.place ? ` · ${m.place}` : ""}`}
                    className={`truncate rounded px-1 py-0.5 text-start text-[0.65rem] ${
                      CHIP_STYLES[m.status] ?? CHIP_STYLES.ready
                    }`}
                  >
                    {m.scheduled_start
                      ? new Date(m.scheduled_start * 1000).toLocaleTimeString(
                          [],
                          {
                            hour: "2-digit",
                            minute: "2-digit",
                          },
                        )
                      : t("No fixed time · ad hoc")}{" "}
                    {m.title}
                  </button>
                ))}
                {items.length > 3 && (
                  <span className="text-[0.65rem] text-muted">
                    +{items.length - 3} {t("more", "أخرى")}
                  </span>
                )}
              </div>
            );
          })}
        </div>
      </Panel>

      <Panel title="All meetings">
        <div className="flex flex-col gap-2">
          {!loading && !error && sorted.length === 0 && (
            <EmptyState>
              No meetings yet. Use “+ Schedule meeting” in the sidebar.
            </EmptyState>
          )}
          {sorted.map((m) => (
            <MeetingCard key={m.id} meeting={m} />
          ))}
        </div>
      </Panel>
    </>
  );
}
