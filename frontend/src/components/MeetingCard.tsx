"use client";

import { useI18n } from "@/lib/i18n";
import Link from "next/link";
import type { MeetingRow } from "@/lib/types";
import { Icon } from "./Icon";
import { Button, StatusBadge, formatWhen } from "./ui";

/**
 * One meeting in a list. Stacks vertically rather than packing into a single
 * row, because the dashboard shows these in three narrow columns where a
 * one-line layout wraps the title into a ragged column of single words.
 */
export function MeetingCard({
  meeting,
  actions,
}: {
  meeting: MeetingRow;
  actions?: {
    label: string;
    onClick: () => void;
    variant?: "primary" | "secondary";
    disabled?: boolean;
  }[];
}) {
  const { t, language } = useI18n();
  const details: string[] = [];
  if (meeting.place) details.push(meeting.place);
  if (meeting.invitees.length)
    details.push(`${meeting.invitees.length} ${t("invited", "مدعو")}`);

  return (
    <div className="meeting-card">
      <div className="flex items-start gap-2">
        
        <Link
          href={`/meetings/${meeting.id}`}
          dir="auto" className="min-w-0 flex-1 text-start text-base font-semibold leading-snug hover:text-accent"
        >
          {meeting.title}
        </Link>
        <StatusBadge status={meeting.status} />
      </div>

      <p className="flex items-center gap-2 text-xs text-muted"><Icon name="clock" width={15} height={15} />{t(formatWhen(meeting, language))}</p>
      {details.length > 0 && (
        <p className="text-xs text-muted">{details.join(" · ")}</p>
      )}

      {actions && actions.length > 0 && (
        <div className="mt-1 flex flex-wrap gap-2 border-t border-line pt-4">
          {actions.map((a) => (
            <Button
              key={a.label}
              variant={a.variant ?? "secondary"}
              className="px-2 py-1 text-xs"
              onClick={a.onClick}
              disabled={a.disabled}
            >
              {a.label}
            </Button>
          ))}
        </div>
      )}
    </div>
  );
}
