"use client";

/**
 * The frame every signed-in page renders inside: sidebar on the left, routed
 * page on the right. The login page opts out — it has no sidebar — which
 * AuthGate handles by rendering public routes outside this shell.
 */

import { usePathname, useRouter } from "next/navigation";
import type { ReactNode } from "react";

import { useAuth } from "@/lib/auth";
import Link from "next/link";
import { useI18n } from "@/lib/i18n";
import { Icon } from "./Icon";
import { Sidebar } from "./Sidebar";
import { CommandPalette } from "./CommandPalette";
import { UpcomingReminder } from "./UpcomingReminder";

export function AppShell({ children }: { children: ReactNode }) {
  const router = useRouter();
  const pathname = usePathname();
  const { user } = useAuth();
  const { t } = useI18n();
  const section = pathname === "/meetings/new" ? t("New meeting", "اجتماع جديد") : pathname.startsWith("/meetings/") ? t("Meeting", "الاجتماع") : ({ "/dashboard": t("Overview", "نظرة عامة"), "/calendar": t("Calendar", "التقويم"), "/teams": t("Teams", "الفرق"), "/admin": t("Administration", "الإدارة"), "/guide": t("User guide", "دليل المستخدم"), "/actions": t("Action items", "بنود العمل"), "/search": t("Search", "البحث") }[pathname] || t("Workspace", "مساحة العمل"));

  // The meeting room is a full-screen presentation, outside the workspace frame.
  if (pathname === "/login" || !user || /^\/meetings\/[^/]+\/room$/.test(pathname)) return <>{children}</>;

  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <a href="#main-content" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:start-2 focus:z-50 focus:rounded-lg focus:bg-panel focus:p-3">{t("Skip to content", "انتقل إلى المحتوى")}</a>
      <Sidebar
        onSchedule={() => router.push("/meetings/new")}
      />
      <div className="min-w-0 flex-1">
        <header className="workspace-topbar">
          <div className="flex items-center gap-3 text-sm"><span className="hidden text-muted sm:inline">{t("Workspace", "مساحة العمل")}</span><span className="hidden text-line sm:inline">/</span><span className="font-medium">{section}</span></div>
          <Link href="/guide" className="flex items-center gap-2 text-xs font-medium text-muted hover:text-accent"><Icon name="book" width={16} height={16} />{t("Help & getting started", "المساعدة والبدء")}</Link>
        </header>
        <UpcomingReminder />
        <main id="main-content" className="p-5 md:p-8 lg:p-10">
          <div className="mx-auto flex max-w-7xl flex-col gap-6">{children}</div>
        </main>
      </div>
      <CommandPalette />
    </div>
  );
}
