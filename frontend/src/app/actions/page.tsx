"use client";

/**
 * Every action item from every approved summary you can see, in one list you
 * can tick off. Ticking an item records that it was done; it does not change
 * the approved minutes.
 */

import Link from "next/link";
import { useState } from "react";

import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useI18n } from "@/lib/i18n";
import { useAsyncEffect } from "@/lib/useLoader";
import type { TrackedAction } from "@/lib/types";
import { Icon } from "@/components/Icon";
import { useToast } from "@/components/Toast";
import { EmptyState, Panel, inputClass } from "@/components/ui";

type Filter = "open" | "mine" | "done" | "all";

export default function ActionsPage() {
  const { t, language } = useI18n();
  const { user } = useAuth();
  const notify = useToast();
  const [rows, setRows] = useState<TrackedAction[] | null>(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState<Filter>("open");
  const [query, setQuery] = useState("");
  const [saving, setSaving] = useState<string | null>(null);

  useAsyncEffect(async (isCurrent) => {
    try {
      const data = await api.listActions();
      if (isCurrent()) setRows(data);
    } catch (e) {
      if (isCurrent()) setError((e as Error).message);
    }
  }, []);

  const key = (a: TrackedAction) => `${a.meeting_id}:${a.index}`;
  const toggle = async (a: TrackedAction) => {
    const done = !a.done;
    setSaving(key(a));
    setRows((all) => all?.map((x) => (key(x) === key(a) ? { ...x, done } : x)) ?? null);
    try {
      await api.setActionDone(a.meeting_id, a.index, done);
      notify(done ? t("Marked as done", "تم التحديد كمنجز") : t("Reopened", "أُعيد فتحه"));
    } catch (e) {
      setRows((all) => all?.map((x) => (key(x) === key(a) ? { ...x, done: !done } : x)) ?? null);
      notify((e as Error).message, "error");
    } finally {
      setSaving(null);
    }
  };

  // "Mine" matches the free-text owner against the signed-in name or account,
  // since owners are written as said in the meeting, not picked from a list.
  const me = [user?.name, user?.account, user?.account.split("@")[0]]
    .filter(Boolean)
    .map((s) => s!.toLocaleLowerCase());
  const isMine = (a: TrackedAction) => {
    const owner = (a.owner ?? "").toLocaleLowerCase();
    return !!owner && me.some((m) => owner.includes(m) || m.includes(owner));
  };

  const all = rows ?? [];
  const groups: { id: Filter; label: string; rows: TrackedAction[] }[] = [
    { id: "open", label: t("Open", "مفتوحة"), rows: all.filter((a) => !a.done) },
    { id: "mine", label: t("Assigned to me", "المسندة إليّ"), rows: all.filter((a) => !a.done && isMine(a)) },
    { id: "done", label: t("Done", "منجزة"), rows: all.filter((a) => a.done) },
    { id: "all", label: t("All", "الكل"), rows: all },
  ];
  const q = query.trim().toLocaleLowerCase();
  const shown = groups
    .find((g) => g.id === filter)!
    .rows.filter((a) =>
      !q || [a.description_en, a.description_ar, a.owner, a.meeting_title].join(" ").toLocaleLowerCase().includes(q),
    )
    .sort((a, b) => Number(a.done) - Number(b.done) || b.meeting_start - a.meeting_start);
  const total = all.length;
  const doneCount = all.filter((a) => a.done).length;
  const pct = total ? Math.round((doneCount / total) * 100) : 0;

  return (
    <>
      <div>
        <p className="eyebrow mb-2">{t("Follow through", "تابع التنفيذ")}</p>
        <h1 className="page-heading">{t("Action items", "بنود العمل")}</h1>
        <p className="mt-3 max-w-2xl text-sm leading-6 text-muted">
          {t(
            "Everything agreed in your approved meeting summaries, in one place. Tick items off as they get done.",
            "كل ما تم الاتفاق عليه في ملخصات اجتماعاتك المعتمدة في مكان واحد. حدّد البنود عند إنجازها.",
          )}
        </p>
      </div>

      <div className="stat-grid grid gap-4 sm:grid-cols-3">
        {[
          { label: t("Open", "مفتوحة"), value: total - doneCount, icon: "checklist" as const },
          { label: t("Assigned to me", "المسندة إليّ"), value: groups[1].rows.length, icon: "user" as const },
          { label: t("Completed", "المكتملة"), value: `${pct}%`, icon: "check" as const },
        ].map((s) => (
          <div key={s.label} className="stat-card">
            <span className="stat-icon"><Icon name={s.icon} /></span>
            <div className="min-w-0">
              <p className="stat-label text-xs font-medium text-muted">{s.label}</p>
              <p className="stat-value mt-1 text-3xl font-semibold tabular-nums tracking-tight">{rows === null ? "—" : s.value}</p>
            </div>
          </div>
        ))}
      </div>

      <Panel>
        <div className="mb-5 space-y-4">
          <div className="flex gap-1 overflow-x-auto rounded-xl bg-canvas p-1">
            {groups.map((g) => (
              <button key={g.id} className="filter-button" aria-pressed={filter === g.id} onClick={() => setFilter(g.id)}>
                {g.label}
                <span className="ms-2 text-[11px] opacity-70">{rows === null ? "—" : g.rows.length}</span>
              </button>
            ))}
          </div>
          <label className="relative block">
            <span className="sr-only">{t("Filter action items", "تصفية بنود العمل")}</span>
            <Icon name="search" className="pointer-events-none absolute start-3 top-3 text-muted" width={18} height={18} />
            <input type="search" className={`${inputClass} ps-10`} placeholder={t("Filter by task, owner or meeting…", "صفِّ حسب المهمة أو المسؤول أو الاجتماع…")} value={query} onChange={(e) => setQuery(e.target.value)} />
          </label>
        </div>

        {error && <p role="alert" className="mb-4 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</p>}
        {rows === null && !error ? (
          <div role="status" className="space-y-3">{[1, 2, 3].map((n) => <div key={n} className="h-20 animate-pulse rounded-xl bg-canvas" />)}</div>
        ) : shown.length === 0 ? (
          <EmptyState>
            {total === 0
              ? t("No action items yet. They appear here once a meeting summary is approved.", "لا توجد بنود عمل بعد. تظهر هنا بعد اعتماد ملخص الاجتماع.")
              : filter === "mine"
                ? t("Nothing assigned to you by name. Owners come from what was said in the meeting.", "لا شيء مسند إليك بالاسم. يُحدد المسؤول مما قيل في الاجتماع.")
                : t("Nothing here. Nice work.", "لا شيء هنا. عمل رائع.")}
          </EmptyState>
        ) : (
          <ul className="space-y-2">
            {shown.map((a) => (
              <li key={key(a)} className={`flex items-start gap-3 rounded-xl border border-line p-4 transition-opacity ${a.done ? "opacity-60" : ""}`}>
                <input
                  type="checkbox"
                  checked={a.done}
                  disabled={saving === key(a)}
                  onChange={() => toggle(a)}
                  aria-label={t("Done", "منجز")}
                  className="mt-1 h-5 w-5 shrink-0 accent-[var(--color-accent)]"
                />
                <div className="min-w-0 flex-1">
                  <p dir="auto" className={`text-sm font-medium leading-6 ${a.done ? "line-through" : ""}`}>
                    {(language === "ar" ? a.description_ar : a.description_en) || a.description_en || a.description_ar}
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted">
                    <span className="flex items-center gap-1.5"><Icon name="user" width={14} height={14} />{a.owner || t("No owner named", "لم يُحدد مسؤول")}</span>
                    <span className="flex items-center gap-1.5"><Icon name="clock" width={14} height={14} />{a.due || t("No deadline", "دون موعد")}</span>
                    <Link href={`/meetings/${a.meeting_id}?tab=summary`} className="flex min-w-0 items-center gap-1.5 text-accent hover:underline">
                      <Icon name="video" width={14} height={14} />
                      <span dir="auto" className="truncate">{a.meeting_title}</span>
                    </Link>
                  </div>
                </div>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </>
  );
}
