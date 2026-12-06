"use client";

/**
 * ⌘K / Ctrl+K: jump to any page or meeting by typing a few letters, or send
 * the text to search across every meeting. Opens from the keyboard anywhere
 * in the workspace, or from the "Jump to…" button in the sidebar.
 */

import { useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";

import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useI18n } from "@/lib/i18n";
import type { MeetingRow } from "@/lib/types";
import { Icon } from "./Icon";
import { formatWhen } from "./ui";

type Item = { id: string; label: string; hint?: string; icon: Parameters<typeof Icon>[0]["name"]; go: () => void };

export function CommandPalette() {
  const router = useRouter();
  const { user } = useAuth();
  const { t, language } = useI18n();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);
  const [meetings, setMeetings] = useState<MeetingRow[]>([]);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen((v) => !v);
      } else if (e.key === "Escape") setOpen(false);
    };
    const onOpen = () => setOpen(true);
    window.addEventListener("keydown", onKey);
    window.addEventListener("fullsight-palette", onOpen);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("fullsight-palette", onOpen);
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    api.listMeetings().then(setMeetings).catch(() => undefined);
    const focus = setTimeout(() => input.current?.focus());
    return () => clearTimeout(focus);
  }, [open]);

  const close = () => {
    setOpen(false);
    setQuery("");
    setCursor(0);
  };

  const items = useMemo<Item[]>(() => {
    const go = (href: string) => () => {
      router.push(href);
      close();
    };
    const pages: Item[] = [
      { id: "p-overview", label: t("Overview", "نظرة عامة"), icon: "grid", go: go("/dashboard") },
      { id: "p-calendar", label: t("Calendar", "التقويم"), icon: "calendar", go: go("/calendar") },
      { id: "p-actions", label: t("Action items", "بنود العمل"), icon: "checklist", go: go("/actions") },
      { id: "p-search", label: t("Search meetings", "البحث في الاجتماعات"), icon: "search", go: go("/search") },
      { id: "p-new", label: t("Schedule meeting", "جدولة اجتماع"), icon: "plus", go: go("/meetings/new") },
      { id: "p-teams", label: t("Teams", "الفرق"), icon: "users", go: go("/teams") },
      { id: "p-guide", label: t("User guide", "دليل المستخدم"), icon: "book", go: go("/guide") },
      ...(user?.is_admin ? [{ id: "p-admin", label: t("Administration", "الإدارة"), icon: "shield" as const, go: go("/admin") }] : []),
    ];
    const q = query.trim().toLocaleLowerCase();
    const meetingItems: Item[] = [...meetings]
      .sort((a, b) => (b.scheduled_start ?? b.created_at) - (a.scheduled_start ?? a.created_at))
      .map((m) => ({
        id: m.id,
        label: m.title,
        hint: t(formatWhen(m, language)),
        icon: "video" as const,
        go: go(`/meetings/${m.id}`),
      }));
    const match = (i: Item) => !q || `${i.label} ${i.hint ?? ""}`.toLocaleLowerCase().includes(q);
    const found = [...pages.filter(match), ...meetingItems.filter(match).slice(0, 8)];
    if (q)
      found.push({
        id: "search",
        label: t(`Search all meetings for “${query.trim()}”`, `ابحث في كل الاجتماعات عن «${query.trim()}»`),
        icon: "sparkle",
        go: go(`/search?q=${encodeURIComponent(query.trim())}`),
      });
    return found;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query, meetings, language, user]);

  if (!open || !user) return null;
  const active = Math.min(cursor, Math.max(items.length - 1, 0));

  return (
    <div className="palette-backdrop" onMouseDown={(e) => e.target === e.currentTarget && close()}>
      <div className="palette" role="dialog" aria-modal="true" aria-label={t("Jump to", "انتقل إلى")}>
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Icon name="search" className="text-muted" />
          <input
            ref={input}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setCursor(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setCursor((c) => Math.min(c + 1, items.length - 1));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setCursor((c) => Math.max(c - 1, 0));
              } else if (e.key === "Enter") items[active]?.go();
            }}
            role="combobox"
            aria-expanded="true"
            aria-controls="palette-list"
            aria-activedescendant={items[active] ? `palette-${items[active].id}` : undefined}
            placeholder={t("Type a page, a meeting, or anything that was said…", "اكتب صفحة أو اجتماعاً أو أي شيء قيل…")}
            className="h-14 flex-1 bg-transparent text-base outline-none placeholder:text-muted"
          />
          <kbd className="kbd">Esc</kbd>
        </div>
        <ul id="palette-list" role="listbox" className="overflow-y-auto p-2">
          {items.length === 0 && <li className="px-3 py-6 text-center text-sm text-muted">{t("Nothing found", "لا توجد نتائج")}</li>}
          {items.map((item, i) => (
            <li key={item.id} id={`palette-${item.id}`} role="option" aria-selected={i === active}>
              <button className="palette-item" onMouseEnter={() => setCursor(i)} onClick={item.go}>
                <Icon name={item.icon} width={18} height={18} className="shrink-0 opacity-80" />
                <span className="min-w-0 flex-1 truncate" dir="auto">{item.label}</span>
                {item.hint && <span className="shrink-0 text-xs text-muted">{item.hint}</span>}
              </button>
            </li>
          ))}
        </ul>
        <div className="flex items-center gap-4 border-t border-line px-4 py-2 text-[11px] text-muted">
          <span><kbd className="kbd">↑</kbd> <kbd className="kbd">↓</kbd> {t("move", "تنقل")}</span>
          <span><kbd className="kbd">↵</kbd> {t("open", "فتح")}</span>
        </div>
      </div>
    </div>
  );
}
