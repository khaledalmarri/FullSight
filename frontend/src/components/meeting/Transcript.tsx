"use client";

import { useEffect, useMemo, useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { MeetingDetail, TranscriptSegment } from "@/lib/types";
import { Icon } from "@/components/Icon";
import { Panel, inputClass } from "@/components/ui";
import type { Run } from "./run";
import { speakerClass } from "./speakers";

/** The collected transcript: speaker colours, a filter, corrections and pins. */
export function Transcript({
  meeting,
  segments,
  captionLang,
  onLanguage,
  host,
  run,
  reload,
  focusStart,
}: {
  meeting: MeetingDetail;
  segments: TranscriptSegment[];
  captionLang: string;
  onLanguage: (lang: string) => void;
  host: boolean;
  run: Run;
  reload: () => Promise<void>;
  /** Scroll to and flash the segment starting here (from a search result). */
  focusStart?: number | null;
}) {
  const { t } = useI18n();
  const [filter, setFilter] = useState("");
  const [speaker, setSpeaker] = useState("");
  const pinned = useMemo(
    () => new Map((meeting.highlights ?? []).map((h) => [h.segment_id, h])),
    [meeting.highlights],
  );
  const speakers = [...new Set(segments.map((s) => s.speaker_display).filter(Boolean))];
  const q = filter.trim().toLocaleLowerCase();
  const text = (seg: TranscriptSegment) => seg.text[captionLang as keyof typeof seg.text] || seg.text.original;
  const shown = segments.filter(
    (s) => (!speaker || s.speaker_display === speaker) && (!q || text(s).toLocaleLowerCase().includes(q)),
  );
  const canPin = host && meeting.confirmed && meeting.state !== "cancelled";

  const [flash, setFlash] = useState<string | null>(null);
  useEffect(() => {
    if (focusStart == null || !segments.length) return;
    const target = segments.reduce((best, s) =>
      Math.abs(s.start - focusStart) < Math.abs(best.start - focusStart) ? s : best,
    );
    const timer = setTimeout(() => {
      document.getElementById(`segment-${target.id}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
      setFlash(target.id);
    }, 150);
    const clear = setTimeout(() => setFlash(null), 2600);
    return () => {
      clearTimeout(timer);
      clearTimeout(clear);
    };
  }, [focusStart, segments]);

  return (
    <Panel
      title={t("Transcript", "النص")}
      actions={
        <select
          aria-label={t("Transcript language", "لغة النص")}
          className={`${inputClass} max-w-44`}
          value={captionLang}
          onChange={(e) => onLanguage(e.target.value)}
        >
          <option value="original">{t("Original", "الأصلية")}</option>
          <option value="ar">العربية الفصحى</option>
          <option value="en">English</option>
        </select>
      }
    >
      {segments.length > 0 && (
        <div className="mb-3 flex flex-wrap gap-2">
          <label className="relative min-w-48 flex-1">
            <span className="sr-only">{t("Find in transcript", "ابحث في النص")}</span>
            <Icon name="search" className="pointer-events-none absolute start-3 top-3 text-muted" width={16} height={16} />
            <input
              type="search"
              dir="auto"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder={t("Find in transcript…", "ابحث في النص…")}
              className={`${inputClass} ps-9`}
            />
          </label>
          {speakers.length > 1 && (
            <select aria-label={t("Speaker", "المتحدث")} className={`${inputClass} w-auto`} value={speaker} onChange={(e) => setSpeaker(e.target.value)}>
              <option value="">{t("All speakers", "كل المتحدثين")}</option>
              {speakers.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          )}
        </div>
      )}
      <div className="max-h-[32rem] overflow-y-auto rounded-xl bg-canvas p-2">
        {!segments.length && (
          <p className="p-3 text-sm text-muted">
            {t(
              "Live captions appear in the meeting room; the transcript collects here.",
              "تظهر التعليقات المباشرة في غرفة الاجتماع، ويُجمع النص هنا.",
            )}
          </p>
        )}
        {segments.length > 0 && !shown.length && (
          <p className="p-3 text-sm text-muted">{t("No lines match.", "لا توجد أسطر مطابقة.")}</p>
        )}
        {shown.map((seg) => {
          const pin = pinned.get(seg.id);
          return (
            <div
              id={`segment-${seg.id}`}
              key={seg.id}
              className={`group speaker-bar ${speakerClass(seg.speaker)} mb-1 rounded-lg px-3 py-2 text-sm transition-colors ${flash === seg.id ? "bg-accent-soft" : pin ? "bg-panel" : "hover:bg-panel"}`}
            >
              <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
                <span dir="ltr" className="tabular-nums">{seg.timestamp}</span>
                {seg.speaker_display && <span className="speaker-name font-semibold">{seg.speaker_display}</span>}
                {pin && (
                  <span className="flex items-center gap-1 rounded-full bg-accent-soft px-2 py-0.5 text-[11px] font-semibold text-accent">
                    <Icon name="flag" width={11} height={11} />
                    {pin.kind === "decision" ? t("Decision", "قرار") : t("Note", "ملاحظة")}
                  </span>
                )}
                <span className="ms-auto flex gap-3 opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100">
                  {canPin && (
                    <button
                      className="hover:text-accent"
                      onClick={() => run("pin", () => (pin ? api.unpin(meeting.id, pin.id) : api.pin(meeting.id, seg.id, "decision")))}
                    >
                      {pin ? t("Unpin", "إلغاء التثبيت") : t("Pin as decision", "تثبيت كقرار")}
                    </button>
                  )}
                  {host && (
                    <button
                      className="hover:text-accent"
                      onClick={() => {
                        const value = prompt(t("Correct original transcript", "تصحيح النص الأصلي"), seg.text.original);
                        if (value?.trim())
                          run("correct", async () => {
                            await api.correctTranscript(meeting.id, seg.id, value);
                            await reload();
                          });
                      }}
                    >
                      {t("Correct", "تصحيح")}
                    </button>
                  )}
                </span>
              </div>
              <p dir="auto" className="mt-0.5 leading-6">{text(seg)}</p>
            </div>
          );
        })}
      </div>
    </Panel>
  );
}
