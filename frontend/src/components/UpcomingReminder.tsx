"use client";

/**
 * A slim banner when one of your meetings starts within the next 15 minutes
 * (or started in the last 10 and has not gone live). It checks every 30 s and
 * can be dismissed per meeting.
 */

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useI18n } from "@/lib/i18n";
import type { MeetingRow } from "@/lib/types";
import { Icon } from "./Icon";

const LEAD_S = 15 * 60;
const GRACE_S = 10 * 60;

export function UpcomingReminder() {
  const { user } = useAuth();
  const { t } = useI18n();
  const pathname = usePathname();
  const [meetings, setMeetings] = useState<MeetingRow[]>([]);
  const [now, setNow] = useState(() => Date.now() / 1000);
  const [dismissed, setDismissed] = useState<string[]>([]);

  useEffect(() => {
    if (!user) return;
    let alive = true;
    const load = () => api.listMeetings().then((m) => alive && setMeetings(m)).catch(() => undefined);
    load();
    const poll = setInterval(load, 60_000);
    const tick = setInterval(() => setNow(Date.now() / 1000), 30_000);
    return () => {
      alive = false;
      clearInterval(poll);
      clearInterval(tick);
    };
  }, [user]);

  const next = meetings
    .filter(
      (m) =>
        m.confirmed &&
        m.scheduled_start != null &&
        !["ended", "cancelled", "live"].includes(m.state) &&
        !m.declined_by.includes(user?.account ?? "") &&
        !dismissed.includes(m.id) &&
        m.scheduled_start - now <= LEAD_S &&
        now - m.scheduled_start <= GRACE_S,
    )
    .sort((a, b) => a.scheduled_start! - b.scheduled_start!)[0];

  if (!next || pathname === `/meetings/${next.id}`) return null;
  const minutes = Math.round((next.scheduled_start! - now) / 60);
  const when =
    minutes > 0
      ? t(`Starts in ${minutes} min`, `يبدأ خلال ${minutes} دقيقة`)
      : minutes === 0
        ? t("Starting now", "يبدأ الآن")
        : t(`Started ${-minutes} min ago`, `بدأ قبل ${-minutes} دقيقة`);

  return (
    <div role="status" className="flex flex-wrap items-center gap-3 border-b border-line bg-accent-soft px-5 py-2.5 text-sm md:px-8">
      <Icon name="bell" width={18} height={18} className="text-accent" />
      <span className="font-semibold text-accent">{when}</span>
      <span className="min-w-0 flex-1 truncate" dir="auto">{next.title}{next.place ? ` · ${next.place}` : ""}</span>
      <Link href={`/meetings/${next.id}/room`} className="rounded-lg bg-accent px-3 py-1.5 text-xs font-semibold text-accent-ink hover:brightness-110">
        {t("Join", "انضم")}
      </Link>
      <button
        className="icon-button min-h-8 min-w-8"
        aria-label={t("Dismiss", "إغلاق")}
        onClick={() => setDismissed((d) => [...d, next.id])}
      >
        <Icon name="close" width={16} height={16} />
      </button>
    </div>
  );
}
