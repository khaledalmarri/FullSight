"use client";
import Link from "next/link";
import { useState } from "react";
import { useRouter } from "next/navigation";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useI18n } from "@/lib/i18n";
import { useAsyncEffect } from "@/lib/useLoader";
import type { MeetingRow } from "@/lib/types";
import { Button, EmptyState, Panel, inputClass } from "@/components/ui";
import { MeetingCard } from "@/components/MeetingCard";
import { Icon } from "@/components/Icon";

export default function DashboardPage() {
  const { user } = useAuth();
  const { t } = useI18n();
  const router = useRouter();
  const [meetings, setMeetings] = useState<MeetingRow[] | null>(null);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("active");
  const [busy, setBusy] = useState<string | null>(null);
  const load = async () => {
    try { setMeetings(await api.listMeetings()); setError(""); }
    catch (e) { setError((e as Error).message); }
  };
  useAsyncEffect(load, []);
  const run = async (id: string, action: () => Promise<unknown>) => {
    setBusy(id);
    try { await action(); await load(); } catch (e) { setError((e as Error).message); }
    finally { setBusy(null); }
  };
  const declined = (meetings ?? []).filter(m => m.declined_by.includes(user?.account ?? ""));
  const active = (meetings ?? []).filter(m => !declined.includes(m) && !["ended", "cancelled"].includes(m.state)).sort((a,b) => (a.scheduled_start ?? a.created_at) - (b.scheduled_start ?? b.created_at));
  const past = (meetings ?? []).filter(m => !declined.includes(m) && ["ended", "cancelled"].includes(m.state)).sort((a,b) => b.created_at - a.created_at);
  const groups = [
    { id: "active", label: t("Upcoming & active", "القادمة والجارية"), rows: active },
    { id: "past", label: t("Past meetings", "الاجتماعات السابقة"), rows: past },
    { id: "declined", label: t("Declined", "المعتذر عنها"), rows: declined },
  ];
  const selected = groups.find(g => g.id === filter)!;
  const rows = selected.rows.filter(m => [m.title, m.place, m.organizer].join(" ").toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()));
  const stats = [
    { label: t("Upcoming & active", "القادمة والجارية"), count: active.length, icon: "calendar" as const },
    { label: t("Live now", "مباشر الآن"), count: active.filter(m => m.status === "live").length, icon: "video" as const },
    { label: t("Completed meetings", "الاجتماعات المكتملة"), count: past.filter(m => m.state === "ended").length, icon: "check" as const },
  ];
  return <>
    <div className="flex flex-wrap items-end justify-between gap-5">
      <div><p className="eyebrow mb-2">{t("Your workspace, connected", "مساحة عملك، متصلة")}</p><h1 className="page-heading">{t("Meeting overview", "نظرة عامة على الاجتماعات")}</h1><p className="mt-3 max-w-2xl text-sm leading-6 text-muted">{t("Everything you need before, during, and after your meetings.", "كل ما تحتاجه قبل اجتماعاتك وأثناءها وبعدها.")}</p></div>
    </div>
    {error && <div role="alert" className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800"><span>{error}</span><Button variant="secondary" onClick={load}>{t("Try again", "حاول مجدداً")}</Button></div>}
    <div className="stat-grid grid gap-4 sm:grid-cols-3">{stats.map(stat => <div className="stat-card" key={stat.label}><span className="stat-icon"><Icon name={stat.icon} /></span><div className="min-w-0"><p className="stat-label text-xs font-medium text-muted">{stat.label}</p><p className="stat-value mt-1 text-3xl font-semibold tracking-tight tabular-nums">{meetings === null ? "—" : stat.count}</p></div></div>)}</div>
    <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_280px]">
      <Panel title={t("Your meetings", "اجتماعاتك")} actions={<Link href="/calendar" className="flex items-center gap-2 text-xs font-medium text-accent">{t("View calendar", "عرض التقويم")}<Icon name="arrow" width={15} height={15} className="rtl:rotate-180" /></Link>}>
        <div className="mb-5 space-y-4">
          <div className="filter-bar grid grid-cols-3 gap-1 rounded-xl bg-canvas p-1 sm:flex" aria-label={t("Filter meetings", "تصفية الاجتماعات")}>{groups.map(g => <button className="filter-button" key={g.id} aria-pressed={filter === g.id} onClick={() => setFilter(g.id)}>{g.label}<span className="ms-2 text-[11px] opacity-70">{meetings === null ? "—" : g.rows.length}</span></button>)}</div>
          <label className="relative block"><span className="sr-only">{t("Search meetings", "البحث عن اجتماعات")}</span><Icon name="search" className="pointer-events-none absolute start-3 top-3 text-muted" width={18} height={18} /><input type="search" className={`${inputClass} ps-10`} placeholder={t("Search by title, organizer, or location…", "ابحث بالعنوان أو المنظم أو الموقع…")} value={query} onChange={e => setQuery(e.target.value)} /></label>
        </div>
        {meetings === null && error ? <EmptyState>{t("Meetings could not be loaded. Try again when the connection is available.", "تعذر تحميل الاجتماعات. حاول مجدداً عند توفر الاتصال.")}</EmptyState> : meetings === null ? <div role="status" aria-label={t("Loading meetings", "جار تحميل الاجتماعات")} className="space-y-3">{[1,2,3].map(n => <div key={n} className="h-32 animate-pulse rounded-xl bg-canvas" />)}</div> : rows.length ? <div className="space-y-3">{rows.map(m => <MeetingCard key={m.id} meeting={m} actions={[
          { label: t("Open meeting", "فتح الاجتماع"), onClick: () => router.push(`/meetings/${m.id}`), variant: "primary" },
          ...(filter === "active" ? [{ label: t("Decline", "اعتذار"), disabled: busy === m.id, onClick: () => run(m.id, () => api.decline(m.id)) }] : filter === "declined" ? [{ label: t("Restore invitation", "استعادة الدعوة"), disabled: busy === m.id, onClick: () => run(m.id, () => api.undecline(m.id)) }] : []),
        ]} />)}</div> : <div className="rounded-xl border border-dashed border-line px-5 py-12 text-center"><span className="stat-icon mx-auto mb-4"><Icon name={query ? "search" : "calendar"} /></span><h3 className="font-semibold">{query ? t("No matching meetings", "لا توجد اجتماعات مطابقة") : t("A little space in your schedule", "مساحة في جدولك")}</h3><p className="mx-auto mb-5 mt-2 max-w-sm text-sm leading-6 text-muted">{query ? t("Try a different title, organizer, or location.", "جرّب عنواناً أو منظماً أو موقعاً آخر.") : t("Meetings in this section will appear here. Schedule a meeting to get started.", "ستظهر اجتماعات هذا القسم هنا. ابدأ بجدولة اجتماع.")}</p>{query && <Button variant="secondary" onClick={() => setQuery("")}>{t("Clear search", "مسح البحث")}</Button>}</div>}
      </Panel>
      <aside className="space-y-5">
        <div className="rounded-2xl border border-[#cfe4db] bg-[#eaf4ef] p-6"><span className="stat-icon mb-5 bg-white"><Icon name="book" /></span><h2 className="text-lg font-semibold leading-snug">{t("Make every meeting count.", "اجعل لكل اجتماع قيمة.")}</h2><p className="mt-3 text-sm leading-6 text-muted">{t("Bring your documents, follow bilingual captions, and leave with a clear summary.", "أحضر مستنداتك، وتابع التعليقات باللغتين، واختتم بملخص واضح.")}</p><Link href="/guide" className="mt-5 inline-flex items-center gap-2 text-sm font-semibold text-accent">{t("Explore the guide", "استكشف الدليل")}<Icon name="arrow" width={16} height={16} className="rtl:rotate-180" /></Link></div>
        <Panel title={t("A smoother workflow", "سير عمل أكثر سلاسة")}>{[[t("Prepare", "حضّر"),t("Documents and an approved agenda", "مستندات وجدول أعمال معتمد")],[t("Meet", "اجتمع"),t("Live captions and private questions", "تعليقات مباشرة وأسئلة خاصة")],[t("Follow up", "تابع"),t("Review, approve, and share summaries", "راجع الملخصات واعتمدها وشاركها")]].map(([title,body],i) => <div key={title} className="mb-5 flex gap-3 last:mb-0"><span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-line text-[11px] text-accent">{i+1}</span><div><h3 className="text-sm font-medium">{title}</h3><p className="mt-1 text-xs leading-5 text-muted">{body}</p></div></div>)}</Panel>
        <EmptyState>{t("Calls happen in Microsoft Teams. Your meeting context stays here.", "تجري المكالمات في Microsoft Teams، ويبقى محتوى اجتماعك هنا.")}</EmptyState>
      </aside>
    </div>
  </>;
}
