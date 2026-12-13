"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { useI18n } from "@/lib/i18n";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useTheme, type ThemeChoice } from "@/lib/theme";
import type { Health } from "@/lib/types";
import { LogoMark } from "./Logo";
import { Icon } from "./Icon";

/** Short, human names for the runtimes the backend reports. */
function describe(h: Health) {
  const device = h.device === "mps" ? "Apple GPU (Metal)" : h.device === "cuda" ? "NVIDIA GPU (CUDA)" : (h.device ?? "CPU").toUpperCase();
  const model = (id: string) => id.split("/").pop() ?? id;
  return [
    { label: "Speech-to-text", value: `${h.asr_model ? model(h.asr_model) : h.asr_condition === "adapted" ? "Fine-tuned" : "Baseline"} · ${h.asr_backend}` },
    { label: "Language model", value: `${model(h.llm_model)} · ${h.llm_backend}` },
    { label: "Voice", value: h.tts_backend ?? "—" },
    { label: "Search", value: model(h.embedding_model ?? "—") },
    { label: "Runs on", value: device },
  ];
}

function ThemeSwitch() {
  const { choice, setChoice } = useTheme();
  const { t } = useI18n();
  const options: { value: ThemeChoice; icon: "sun" | "moon" | "monitor"; label: string }[] = [
    { value: "light", icon: "sun", label: t("Light", "فاتح") },
    { value: "dark", icon: "moon", label: t("Dark", "داكن") },
    { value: "system", icon: "monitor", label: t("System", "النظام") },
  ];
  return (
    <div className="flex items-center justify-between gap-3 text-xs text-muted">
      {t("Theme", "المظهر")}
      <div role="radiogroup" aria-label={t("Theme", "المظهر")} className="flex rounded-lg border border-line bg-canvas p-0.5">
        {options.map((o) => (
          <button
            key={o.value}
            role="radio"
            aria-checked={choice === o.value}
            title={o.label}
            aria-label={o.label}
            onClick={() => setChoice(o.value)}
            className={`flex h-7 w-8 items-center justify-center rounded-md ${choice === o.value ? "bg-panel text-accent shadow-sm" : "hover:text-ink"}`}
          >
            <Icon name={o.icon} width={15} height={15} />
          </button>
        ))}
      </div>
    </div>
  );
}

export function Sidebar({ onSchedule }: { onSchedule: () => void }) {
  const pathname = usePathname();
  const { t, language, setLanguage } = useI18n();
  const { user, logout } = useAuth();
  const [connection, setConnection] = useState<"checking" | "online" | "offline">("checking");
  const [health, setHealth] = useState<Health | null>(null);
  const [showStatus, setShowStatus] = useState(false);
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    let mounted = true;
    const check = () => api.health().then((h) => { if (mounted) { setConnection("online"); setHealth(h); } }).catch(() => { if (mounted) setConnection("offline"); });
    check();
    const timer = setInterval(check, 60000);
    return () => { mounted = false; clearInterval(timer); };
  }, []);
  const nav = [
    { href: "/dashboard", label: t("Overview", "نظرة عامة"), icon: "grid" as const },
    { href: "/calendar", label: t("Calendar", "التقويم"), icon: "calendar" as const },
    { href: "/actions", label: t("Action items", "بنود العمل"), icon: "checklist" as const },
    { href: "/search", label: t("Search", "البحث"), icon: "search" as const },
    { href: "/teams", label: t("Teams", "الفرق"), icon: "users" as const },
  ];
  return <aside className="workspace-sidebar">
    <div className="flex items-center justify-between gap-3">
      <Link href="/dashboard" className="flex items-center gap-3" onClick={() => setExpanded(false)}>
        <span className="brand-mark"><LogoMark size={25} /></span>
        <span><span dir="ltr" className="block text-lg font-semibold tracking-tight rtl:text-right">Full Sight<span className="text-accent">.</span></span><span className="text-xs text-muted">{t("Meeting workspace", "مساحة الاجتماعات")}</span></span>
      </Link>
      <button className="icon-button mobile-nav-toggle" aria-label={t("Toggle navigation", "إظهار التنقل")} aria-expanded={expanded} aria-controls="workspace-navigation" onClick={() => setExpanded(!expanded)}><Icon name={expanded ? "close" : "menu"} /></button>
    </div>
    <div id="workspace-navigation" className={`${expanded ? "flex" : "hidden"} min-h-0 flex-1 flex-col gap-7 md:flex`}>
      <button onClick={() => { onSchedule(); setExpanded(false); }} className="schedule-button" aria-current={pathname === "/meetings/new" ? "page" : undefined}><Icon name="plus" />{t("Schedule meeting", "جدولة اجتماع")}</button>
      <button onClick={() => { window.dispatchEvent(new Event("fullsight-palette")); setExpanded(false); }} className="-mt-3 flex items-center gap-2 rounded-lg border border-line bg-canvas px-3 py-2 text-sm text-muted hover:text-ink"><Icon name="search" width={16} height={16} /><span className="flex-1 text-start">{t("Jump to…", "انتقل إلى…")}</span><kbd className="kbd">⌘K</kbd></button>
      <div>
        <p className="nav-label">{t("Workspace", "مساحة العمل")}</p>
        <nav aria-label={t("Workspace navigation", "التنقل في مساحة العمل")} className="space-y-1">
          {nav.map(({ href, label, icon }) => {
            const active = pathname === href || (href === "/dashboard" && pathname.startsWith("/meetings/") && pathname !== "/meetings/new");
            return <Link key={href} href={href} className={`nav-link ${active ? "nav-link-active" : ""}`} aria-current={active ? "page" : undefined} onClick={() => setExpanded(false)}><Icon name={icon} />{label}</Link>;
          })}
        </nav>
      </div>
      <div>
        <p className="nav-label">{t("Resources", "الموارد")}</p>
        <nav aria-label={t("Resources", "الموارد")} className="space-y-1">
          {user?.is_admin && <Link href="/admin" className={`nav-link ${pathname === "/admin" ? "nav-link-active" : ""}`} aria-current={pathname === "/admin" ? "page" : undefined} onClick={() => setExpanded(false)}><Icon name="shield" />{t("Administration", "الإدارة")}</Link>}
          <Link href="/guide" className={`nav-link ${pathname === "/guide" ? "nav-link-active" : ""}`} aria-current={pathname === "/guide" ? "page" : undefined} onClick={() => setExpanded(false)}><Icon name="book" />{t("User guide", "دليل المستخدم")}</Link>
        </nav>
      </div>
      <div className="mt-auto space-y-4">
        <label className="flex items-center justify-between gap-3 text-xs text-muted">{t("Language", "اللغة")}<select className="rounded-lg border border-line bg-panel px-2 py-2 text-ink" value={language} onChange={e => setLanguage(e.target.value)}><option value="en">English</option><option value="ar">العربية</option></select></label>
        <ThemeSwitch />
        <div className="relative">
          <button
            onClick={() => setShowStatus(!showStatus)}
            aria-expanded={showStatus}
            className="flex w-full items-center gap-2 rounded-md text-xs text-muted hover:text-ink"
          >
            <span className={`h-1.5 w-1.5 rounded-full ${connection === "online" ? "bg-emerald-600" : connection === "offline" ? "bg-amber-600" : "bg-slate-400"}`} />
            <span className="flex-1 text-start">
              {connection === "online"
                ? health?.device === "mps" || health?.device === "cuda"
                  ? t("AI ready · running on GPU", "الذكاء الاصطناعي جاهز · على المعالج الرسومي")
                  : t("Workspace connected", "مساحة العمل متصلة")
                : connection === "offline" ? t("Connection unavailable", "الاتصال غير متاح") : t("Connecting…", "جار الاتصال…")}
            </span>
            {health && <Icon name="chip" width={14} height={14} />}
          </button>
          {showStatus && health && (
            <div className="popover bottom-7 start-0 w-72 p-4 text-xs" role="dialog" aria-label={t("AI models", "نماذج الذكاء الاصطناعي")}>
              <p className="mb-3 font-semibold text-ink">{t("AI models in use", "النماذج المستخدمة")}</p>
              <dl className="space-y-2">
                {describe(health).map((row) => (
                  <div key={row.label}>
                    <dt className="text-muted">{t(row.label)}</dt>
                    <dd className="break-words font-medium text-ink">{row.value}</dd>
                  </div>
                ))}
              </dl>
            </div>
          )}
        </div>
        <div className="flex items-center gap-3 border-t border-line pt-5">
          <span className="avatar">{(user?.name || user?.account || "U").slice(0, 2).toUpperCase()}</span>
          <div className="min-w-0 flex-1"><p className="truncate text-sm font-semibold">{user?.name}</p><p className="text-xs text-muted">{user?.is_admin ? t("Administrator", "مسؤول") : t("Member", "عضو")}</p></div>
          <button onClick={logout} className="icon-button" aria-label={t("Sign out", "تسجيل الخروج")} title={t("Sign out", "تسجيل الخروج")}><Icon name="logout" /></button>
        </div>
        {user?.must_change_password && <Link href="/admin" className="block text-xs text-warn underline">{t("Change your default password", "غيّر كلمة المرور الافتراضية")}</Link>}
      </div>
    </div>
  </aside>;
}
