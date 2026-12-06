"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";

import { useI18n } from "@/lib/i18n";
import { api } from "@/lib/api";
import type { MeetingRow } from "@/lib/types";
import { Icon } from "@/components/Icon";
import { MeetingCard } from "@/components/MeetingCard";
import { Button, EmptyState, Panel } from "@/components/ui";

type View = "month" | "week" | "list";

const CHIP_STYLES: Record<string, string> = {
  scheduled: "bg-indigo-50 text-indigo-800 border-indigo-200",
  ready: "bg-amber-50 text-amber-800 border-amber-200",
  live: "bg-red-50 text-red-800 border-red-200",
  paused: "bg-amber-50 text-amber-800 border-amber-200",
  ended: "bg-emerald-50 text-emerald-800 border-emerald-200",
  cancelled: "bg-gray-100 text-gray-700 border-gray-200 line-through",
};

const dayKey = (d: Date) => `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`;
const isoDate = (d: Date) =>
  `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const startOf = (m: MeetingRow) => m.scheduled_start ?? m.created_at;

export default function CalendarPage() {
  const router = useRouter();
  const { t, language } = useI18n();
  const today = useMemo(() => {
    const d = new Date();
    d.setHours(0, 0, 0, 0);
    return d;
  }, []);
  const [view, setView] = useState<View>("month");
  const [anchor, setAnchor] = useState(today);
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
      const key = dayKey(new Date(startOf(m) * 1000));
      map.set(key, [...(map.get(key) ?? []), m]);
    }
    for (const list of map.values()) list.sort((a, b) => startOf(a) - startOf(b));
    return map;
  }, [meetings]);

  const shift = (delta: number) => {
    const d = new Date(anchor);
    if (view === "week") d.setDate(d.getDate() + 7 * delta);
    else d.setMonth(d.getMonth() + delta, 1);
    setAnchor(d);
  };

  const weekStart = useMemo(() => {
    const d = new Date(anchor);
    d.setDate(d.getDate() - d.getDay());
    return d;
  }, [anchor]);

  const cells = useMemo(() => {
    const year = anchor.getFullYear();
    const month = anchor.getMonth();
    const first = new Date(year, month, 1);
    const start = new Date(year, month, 1 - first.getDay());
    const daysInMonth = new Date(year, month + 1, 0).getDate();
    const count = Math.ceil((first.getDay() + daysInMonth) / 7) * 7;
    return Array.from({ length: Math.max(count, 35) }, (_, i) => {
      const date = new Date(start.getFullYear(), start.getMonth(), start.getDate() + i);
      return { date, outside: date.getMonth() !== month };
    });
  }, [anchor]);

  const weekDays = Array.from({ length: 7 }, (_, i) => {
    const d = new Date(weekStart);
    d.setDate(d.getDate() + i);
    return d;
  });

  const time = (m: MeetingRow) =>
    m.scheduled_start
      ? new Date(m.scheduled_start * 1000).toLocaleTimeString(language, { hour: "2-digit", minute: "2-digit" })
      : t("Any time", "أي وقت");

  const heading =
    view === "week"
      ? `${weekDays[0].toLocaleDateString(language, { month: "short", day: "numeric" })} – ${weekDays[6].toLocaleDateString(language, { month: "short", day: "numeric", year: "numeric" })}`
      : anchor.toLocaleDateString(language, { month: "long", year: "numeric" });

  const schedule = (d: Date) => router.push(`/meetings/new?date=${isoDate(d)}`);

  const chip = (m: MeetingRow, compact = true) => (
    <Link
      key={m.id}
      href={`/meetings/${m.id}`}
      onClick={(e) => e.stopPropagation()}
      title={`${time(m)} · ${m.title}${m.place ? ` · ${m.place}` : ""}`}
      className={`block min-w-0 truncate rounded-md border px-1.5 py-0.5 text-start ${compact ? "text-[0.68rem]" : "text-xs"} ${CHIP_STYLES[m.status] ?? CHIP_STYLES.ready}`}
      dir="auto"
    >
      {/* Narrow cells keep the title; the time joins it once there is room. */}
      <span className="me-1 hidden font-semibold tabular-nums 2xl:inline" dir="ltr">{time(m)}</span>
      {m.title}
    </Link>
  );

  // Upcoming first, then the most recent past ones.
  const upcoming = [...meetings]
    .filter((m) => !["ended", "cancelled"].includes(m.state))
    .sort((a, b) => startOf(a) - startOf(b));
  const past = [...meetings]
    .filter((m) => ["ended", "cancelled"].includes(m.state))
    .sort((a, b) => startOf(b) - startOf(a));

  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="eyebrow mb-2">{t("Plan ahead", "خطط مسبقاً")}</p>
          <h1 className="page-heading">{t("Calendar", "التقويم")}</h1>
          <p className="mt-3 text-sm text-muted">{t("Click any day to schedule a meeting on it.", "انقر على أي يوم لجدولة اجتماع فيه.")}</p>
        </div>
        <div role="tablist" aria-label={t("Calendar view", "عرض التقويم")} className="flex gap-1 rounded-xl border border-line bg-panel p-1">
          {([
            ["month", t("Month", "شهر"), "calendar"],
            ["week", t("Week", "أسبوع"), "week"],
            ["list", t("List", "قائمة"), "list"],
          ] as const).map(([v, label, icon]) => (
            <button key={v} role="tab" aria-selected={view === v} className="tab-button flex items-center gap-2 py-2" onClick={() => setView(v)}>
              <Icon name={icon} width={16} height={16} />
              {label}
            </button>
          ))}
        </div>
      </div>
      {error && <p role="alert" className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">{t("Calendar could not be loaded. Refresh to try again.", "تعذر تحميل التقويم. حدّث الصفحة للمحاولة مجدداً.")}</p>}

      {view !== "list" && (
        <Panel>
          <div className="mb-4 flex flex-wrap items-center gap-2">
            <Button variant="secondary" onClick={() => shift(-1)} aria-label={view === "week" ? t("Previous week", "الأسبوع السابق") : t("Previous month", "الشهر السابق")}>
              <Icon name="back" width={16} height={16} className="rtl:rotate-180" />
            </Button>
            <Button variant="secondary" onClick={() => shift(1)} aria-label={view === "week" ? t("Next week", "الأسبوع التالي") : t("Next month", "الشهر التالي")}>
              <Icon name="arrow" width={16} height={16} className="rtl:rotate-180" />
            </Button>
            <h2 className="mx-2 text-base font-semibold">{heading}</h2>
            <Button variant="secondary" className="ms-auto" onClick={() => setAnchor(today)}>
              Today
            </Button>
          </div>

          {view === "month" ? (
            <div className="grid grid-cols-7 gap-px overflow-hidden rounded-lg border border-line bg-line">
              {weekDays.map((d) => (
                <div key={d.getDay()} className="bg-canvas py-2 text-center text-[0.7rem] font-semibold uppercase tracking-wide text-muted">
                  {d.toLocaleDateString(language, { weekday: "short" })}
                </div>
              ))}
              {cells.map(({ date, outside }) => {
                const items = byDay.get(dayKey(date)) ?? [];
                const isToday = date.getTime() === today.getTime();
                return (
                  <div
                    key={date.toISOString()}
                    role="button"
                    tabIndex={0}
                    aria-label={`${date.toLocaleDateString(language, { weekday: "long", month: "long", day: "numeric" })} · ${items.length ? t(`${items.length} meeting(s)`, `${items.length} اجتماع`) : t("Schedule a meeting", "جدولة اجتماع")}`}
                    onClick={() => schedule(date)}
                    onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), schedule(date))}
                    className={`group flex min-h-24 min-w-0 cursor-pointer flex-col gap-1 p-1.5 transition-colors hover:bg-accent-soft/50 md:min-h-32 md:p-2 ${outside ? "bg-canvas" : "bg-panel"}`}
                  >
                    <div className="flex items-center justify-between">
                      <span
                        className={`inline-flex h-6 min-w-6 items-center justify-center rounded-full px-1 text-xs font-medium ${
                          isToday ? "bg-accent text-accent-ink" : outside ? "text-muted" : ""
                        }`}
                      >
                        {date.getDate()}
                      </span>
                      <Icon name="plus" width={14} height={14} className="text-accent opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100" />
                    </div>
                    {items.slice(0, 3).map((m) => chip(m))}
                    {items.length > 3 && (
                      <span className="text-[0.65rem] font-medium text-muted">+{items.length - 3} {t("more", "أخرى")}</span>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="grid gap-px overflow-hidden rounded-lg border border-line bg-line md:grid-cols-7">
              {weekDays.map((date) => {
                const items = byDay.get(dayKey(date)) ?? [];
                const isToday = date.getTime() === today.getTime();
                return (
                  <div key={date.toISOString()} className="flex min-h-28 min-w-0 flex-col gap-2 bg-panel p-2 md:min-h-80">
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <p className="text-[0.7rem] font-semibold uppercase tracking-wide text-muted">
                          {date.toLocaleDateString(language, { weekday: "short" })}
                        </p>
                        <p className={`mt-0.5 inline-flex h-7 min-w-7 items-center justify-center rounded-full text-sm font-semibold ${isToday ? "bg-accent px-1 text-accent-ink" : ""}`}>
                          {date.getDate()}
                        </p>
                      </div>
                      <button
                        className="icon-button min-h-7 min-w-7"
                        aria-label={t("Schedule a meeting on this day", "جدولة اجتماع في هذا اليوم")}
                        onClick={() => schedule(date)}
                      >
                        <Icon name="plus" width={16} height={16} />
                      </button>
                    </div>
                    {items.map((m) => (
                      <Link
                        key={m.id}
                        href={`/meetings/${m.id}`}
                        className={`block rounded-lg border p-2 text-xs ${CHIP_STYLES[m.status] ?? CHIP_STYLES.ready}`}
                      >
                        <span className="block font-semibold tabular-nums" dir="ltr">{time(m)}</span>
                        <span className="mt-0.5 block break-words font-medium" dir="auto">{m.title}</span>
                        {m.place && <span className="mt-0.5 block truncate opacity-80" dir="auto">{m.place}</span>}
                      </Link>
                    ))}
                  </div>
                );
              })}
            </div>
          )}
          <div className="mt-4 flex flex-wrap gap-3 text-xs text-muted">
            {(["scheduled", "ready", "live", "ended", "cancelled"] as const).map((s) => (
              <span key={s} className="flex items-center gap-1.5">
                <span className={`h-2.5 w-2.5 rounded-full border ${CHIP_STYLES[s]}`} />
                {t(s)}
              </span>
            ))}
          </div>
        </Panel>
      )}

      {view === "list" && (
        <>
          {loading && <p role="status" className="text-sm text-muted">{t("Loading calendar…", "جار تحميل التقويم…")}</p>}
          <Panel title={t("Coming up", "القادمة")}>
            <div className="flex flex-col gap-3">
              {!loading && upcoming.length === 0 && <EmptyState>{t("Nothing scheduled. Pick a day in Month view to add a meeting.", "لا توجد مواعيد. اختر يوماً في عرض الشهر لإضافة اجتماع.")}</EmptyState>}
              {upcoming.map((m) => <MeetingCard key={m.id} meeting={m} />)}
            </div>
          </Panel>
          {past.length > 0 && (
            <Panel title={t("Earlier", "السابقة")}>
              <div className="flex flex-col gap-3">
                {past.map((m) => <MeetingCard key={m.id} meeting={m} />)}
              </div>
            </Panel>
          )}
        </>
      )}
    </>
  );
}
