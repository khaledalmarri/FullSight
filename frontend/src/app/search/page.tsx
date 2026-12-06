"use client";

/**
 * Search everything that was said, decided or shared, across every meeting
 * the signed-in account can open. Results link straight to the moment: a
 * transcript line, a decision in the summary, or a page of a document.
 */

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";

import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { SearchResult } from "@/lib/types";
import { Icon } from "@/components/Icon";
import { EmptyState, Panel, Spinner, inputClass } from "@/components/ui";

const KIND: Record<SearchResult["kind"], [string, string, Parameters<typeof Icon>[0]["name"]]> = {
  transcript: ["Said in the meeting", "قيل في الاجتماع", "mic"],
  decision: ["Decision", "قرار", "flag"],
  action: ["Action item", "بند عمل", "checklist"],
  topic: ["Discussion point", "نقطة نقاش", "list"],
  agenda: ["Agenda", "جدول الأعمال", "list"],
  document: ["Document", "مستند", "file"],
};

const EXAMPLES: [string, string][] = [
  ["budget", "الميزانية"],
  ["what did we decide", "ماذا قررنا"],
  ["deadline", "الموعد النهائي"],
];

function resultHref(r: SearchResult): string {
  const base = `/meetings/${r.meeting_id}`;
  if (r.kind === "document" && r.source)
    return `${base}/room?doc=${encodeURIComponent(r.source)}&page=${r.page ?? 1}`;
  if (r.kind === "transcript" && r.start != null) return `${base}?tab=transcript&at=${r.start}`;
  if (r.kind === "agenda") return `${base}?tab=agenda`;
  return `${base}?tab=summary`;
}

export default function SearchPage() {
  return (
    <Suspense fallback={null}>
      <Search />
    </Suspense>
  );
}

function Search() {
  const { t, language } = useI18n();
  const router = useRouter();
  const params = useSearchParams();
  const initial = params.get("q") ?? "";
  const [query, setQuery] = useState(initial);
  const [results, setResults] = useState<SearchResult[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [kind, setKind] = useState<SearchResult["kind"] | "all">("all");

  useEffect(() => {
    if (!initial.trim()) return;
    let alive = true;
    // Deferred so the loading state is set from a callback, not the effect body.
    const timer = setTimeout(() => {
      setLoading(true);
      setError("");
      api
        .search(initial)
        .then((r) => alive && setResults(r.results))
        .catch((e) => alive && setError((e as Error).message))
        .finally(() => alive && setLoading(false));
    });
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [initial]);

  const submit = (q: string) => {
    setKind("all");
    router.replace(`/search?q=${encodeURIComponent(q.trim())}`);
  };

  const shown = (results ?? []).filter((r) => kind === "all" || r.kind === kind);
  const counts = (results ?? []).reduce<Record<string, number>>((acc, r) => ({ ...acc, [r.kind]: (acc[r.kind] ?? 0) + 1 }), {});
  const groups = shown.reduce<{ id: string; title: string; start: number; rows: SearchResult[] }[]>((acc, r) => {
    const g = acc.find((x) => x.id === r.meeting_id);
    if (g) g.rows.push(r);
    else acc.push({ id: r.meeting_id, title: r.meeting_title, start: r.meeting_start, rows: [r] });
    return acc;
  }, []);

  return (
    <>
      <div>
        <p className="eyebrow mb-2">{t("Across all your meetings", "في جميع اجتماعاتك")}</p>
        <h1 className="page-heading">{t("Search", "البحث")}</h1>
        <p className="mt-3 max-w-2xl text-sm leading-6 text-muted">
          {t(
            "Ask in Arabic or English. Full Sight matches meaning, not just words, across transcripts, decisions, action items, agendas and documents.",
            "اسأل بالعربية أو الإنجليزية. يطابق Full Sight المعنى لا الكلمات فقط، في النصوص والقرارات وبنود العمل وجداول الأعمال والمستندات.",
          )}
        </p>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (query.trim()) submit(query);
        }}
        className="flex gap-2"
      >
        <label className="relative min-w-0 flex-1">
          <span className="sr-only">{t("Search all meetings", "البحث في كل الاجتماعات")}</span>
          <Icon name="search" className="pointer-events-none absolute start-4 top-1/2 -translate-y-1/2 text-muted" />
          <input
            type="search"
            dir="auto"
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t("e.g. What did we decide about the budget?", "مثال: ماذا قررنا بشأن الميزانية؟")}
            className={`${inputClass} h-14 rounded-2xl ps-12 text-base`}
          />
        </label>
        <button type="submit" className="shrink-0 rounded-2xl bg-accent px-6 text-sm font-semibold text-accent-ink hover:brightness-110">
          {t("Search", "بحث")}
        </button>
      </form>

      {!initial && (
        <div className="flex flex-wrap items-center gap-2 text-sm text-muted">
          {t("Try:", "جرّب:")}
          {EXAMPLES.map(([en, ar]) => {
            const q = language === "ar" ? ar : en;
            return (
              <button key={en} onClick={() => { setQuery(q); submit(q); }} className="rounded-full border border-line bg-panel px-3 py-1 text-ink hover:border-accent hover:text-accent">
                {q}
              </button>
            );
          })}
        </div>
      )}

      {loading && (
        <p role="status" className="flex items-center gap-2 text-sm text-muted">
          <Spinner className="text-accent" /> {t("Searching your meetings…", "جار البحث في اجتماعاتك…")}
        </p>
      )}
      {error && <p role="alert" className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</p>}

      {results && !loading && (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <button className="filter-button border border-line" aria-pressed={kind === "all"} onClick={() => setKind("all")}>
              {t("All", "الكل")} <span className="ms-1 opacity-70">{results.length}</span>
            </button>
            {(Object.keys(KIND) as SearchResult["kind"][]).filter((k) => counts[k]).map((k) => (
              <button key={k} className="filter-button border border-line" aria-pressed={kind === k} onClick={() => setKind(k)}>
                {t(KIND[k][0], KIND[k][1])} <span className="ms-1 opacity-70">{counts[k]}</span>
              </button>
            ))}
          </div>

          {groups.length === 0 ? (
            <EmptyState>
              {t(
                "Nothing in your meetings matches that. Try other words, or the other language.",
                "لا شيء في اجتماعاتك يطابق ذلك. جرّب كلمات أخرى أو اللغة الأخرى.",
              )}
            </EmptyState>
          ) : (
            groups.map((g) => (
              <Panel
                key={g.id}
                title={g.title}
                actions={
                  <Link href={`/meetings/${g.id}`} className="flex items-center gap-1.5 text-xs font-medium text-accent">
                    {new Date(g.start * 1000).toLocaleDateString(language, { day: "numeric", month: "short", year: "numeric" })}
                    <Icon name="arrow" width={14} height={14} className="rtl:rotate-180" />
                  </Link>
                }
              >
                <ul className="divide-y divide-line">
                  {g.rows.map((r, i) => (
                    <li key={i}>
                      <Link href={resultHref(r)} className="flex gap-3 rounded-lg px-2 py-3 hover:bg-canvas">
                        <span className="stat-icon h-9 w-9 shrink-0"><Icon name={KIND[r.kind][2]} width={17} height={17} /></span>
                        <span className="min-w-0 flex-1">
                          <span className="flex flex-wrap items-center gap-2 text-xs text-muted">
                            <span className="font-semibold text-accent">{t(KIND[r.kind][0], KIND[r.kind][1])}</span>
                            {r.source && <span dir="auto" className="truncate">{r.source}</span>}
                            {r.locator && <span dir="ltr" className="rounded bg-canvas px-1.5">{r.locator}</span>}
                          </span>
                          <span dir="auto" className="mt-1 block whitespace-pre-line text-sm leading-6 text-ink line-clamp-3">{r.text}</span>
                        </span>
                      </Link>
                    </li>
                  ))}
                </ul>
              </Panel>
            ))
          )}
        </>
      )}
    </>
  );
}
