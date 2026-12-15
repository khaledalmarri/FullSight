"use client";

/**
 * One meeting: its header and actions, then the work in tabs: Agenda,
 * Transcript & questions, Summary & follow-up. The tab is in the URL
 * (`?tab=`), so search results and links can open the right one, and
 * `?at=<seconds>` scrolls the transcript to a moment.
 */

import { useParams, useRouter, useSearchParams } from "next/navigation";
import Link from "next/link";
import { Suspense, useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useI18n } from "@/lib/i18n";
import { useAsyncEffect } from "@/lib/useLoader";
import type { Answer, MeetingDetail, TranscriptSegment } from "@/lib/types";
import {
  Button,
  Panel,
  StatusBadge,
  formatWhen,
  ErrorState,
  PageSkeleton,
  Spinner,
} from "@/components/ui";
import { Icon } from "@/components/Icon";
import { useToast } from "@/components/Toast";
import { Agenda } from "@/components/meeting/Agenda";
import { Chat } from "@/components/meeting/Chat";
import { Setup } from "@/components/meeting/Setup";
import { Summary } from "@/components/meeting/Summary";
import { Transcript } from "@/components/meeting/Transcript";
import { endMeeting, type Run } from "@/components/meeting/run";

type Tab = "agenda" | "transcript" | "summary";

/** What to confirm after an action succeeds; unlisted actions stay quiet. */
const DONE: Record<string, [string, string]> = {
  confirm: ["Meeting confirmed. Invitations are out.", "تم تأكيد الاجتماع وإرسال الدعوات."],
  cancel: ["Meeting cancelled.", "تم إلغاء الاجتماع."],
  end: ["Meeting ended. Draft summaries are ready.", "انتهى الاجتماع. مسودات الملخصات جاهزة."],
  setup: ["Setup saved.", "تم حفظ الإعداد."],
  upload: ["Documents uploaded.", "تم رفع المستندات."],
  agenda: ["Agenda drafted.", "تم إعداد جدول الأعمال."],
  approve: ["Approved.", "تم الاعتماد."],
  rewrite: ["Agenda rewritten.", "أعيدت صياغة جدول الأعمال."],
  save: ["Edits saved. Approve again to share.", "حُفظت التعديلات. اعتمد مجدداً للمشاركة."],
  audio: ["Audio summary ready.", "الملخص الصوتي جاهز."],
  copy: ["Actions copied.", "تم نسخ الإجراءات."],
  done: ["Marked as done.", "تم التحديد كمنجز."],
  pin: ["Pin updated.", "تم تحديث التثبيت."],
  correct: ["Transcript corrected.", "تم تصحيح النص."],
  speaker: ["Speaker renamed.", "تمت تسمية المتحدث."],
  reuse: ["Added to the draft agenda.", "أضيف إلى مسودة جدول الأعمال."],
  summary: ["Draft summaries regenerated.", "أعيد إنشاء مسودات الملخصات."],
};

export default function MeetingPage() {
  return (
    <Suspense fallback={null}>
      <Meeting />
    </Suspense>
  );
}

function Meeting() {
  const { id } = useParams<{ id: string }>();
  const params = useSearchParams();
  const router = useRouter();
  const { user } = useAuth();
  const { t, language } = useI18n();
  const notify = useToast();
  const [meeting, setMeeting] = useState<MeetingDetail | null>(null);
  const [error, setError] = useState("");
  // 404/403 on the first load: the page shows a full message and stops polling.
  const [blocked, setBlocked] = useState<number | null>(null);
  const [busy, setBusy] = useState("");
  const [segments, setSegments] = useState<TranscriptSegment[]>([]);
  const [captionLang, setCaptionLang] = useState("original");
  const requested = params.get("tab") as Tab | null;
  const at = params.get("at");

  const refresh = useCallback(async () => {
    setMeeting(await api.getMeeting(id));
  }, [id]);
  const loadTranscript = useCallback(
    async (lang: string) => setSegments((await api.transcript(id, lang)).segments),
    [id],
  );
  useAsyncEffect(async () => {
    try {
      await refresh();
      await loadTranscript("original");
    } catch (e) {
      if (e instanceof ApiError && (e.status === 404 || e.status === 403)) setBlocked(e.status);
      setError((e as Error).message);
    }
  }, [refresh, loadTranscript]);
  useEffect(() => {
    if (blocked) return;
    const timer = setInterval(
      () => refresh().catch((e) => {
        if (e instanceof ApiError && (e.status === 404 || e.status === 403)) setBlocked(e.status);
        setError(e.message);
      }),
      5000,
    );
    return () => clearInterval(timer);
  }, [refresh, blocked]);
  // Older links point at #meeting-summary; send them to the Summary tab.
  useEffect(() => {
    if (window.location.hash === "#meeting-summary") router.replace(`/meetings/${id}?tab=summary`, { scroll: false });
  }, [id, router]);

  const run: Run = async (label, action) => {
    setBusy(label);
    setError("");
    try {
      await action();
      await refresh();
      if (DONE[label]) notify(t(...DONE[label]));
    } catch (e) {
      setError((e as Error).message);
      notify((e as Error).message, "error");
    } finally {
      setBusy("");
    }
  };

  if (blocked === 404)
    return (
      <ErrorState
        title={t("Meeting not found", "الاجتماع غير موجود")}
        message={t("This meeting may have been deleted, or the link is wrong.", "ربما حُذف هذا الاجتماع أو أن الرابط غير صحيح.")}
      />
    );
  if (blocked === 403)
    return (
      <ErrorState
        title={t("You don't have access to this meeting", "ليس لديك صلاحية الوصول إلى هذا الاجتماع")}
        message={t(
          "Only the organizer and invited accounts can open it. Ask the organizer to invite you.",
          "يمكن فتحه للمنظم والحسابات المدعوة فقط. اطلب من المنظم دعوتك.",
        )}
      />
    );
  if (!meeting)
    return error ? (
      <ErrorState title={t("The meeting could not be loaded", "تعذر تحميل الاجتماع")} message={error} />
    ) : (
      <PageSkeleton label={t("Loading meeting…", "جار تحميل الاجتماع…")} />
    );

  const host = meeting.organizer === user?.account;
  const editable = host && meeting.state === "prepared";
  const canEnter = meeting.confirmed && meeting.state !== "cancelled";
  const canTrack = host && meeting.confirmed && meeting.state !== "cancelled" && meeting.state !== "prepared";
  // A sensible default: prepare the agenda first, follow along while live,
  // review the summary afterwards.
  const tab: Tab =
    requested && ["agenda", "transcript", "summary"].includes(requested)
      ? requested
      : meeting.state === "ended"
        ? "summary"
        : ["live", "paused"].includes(meeting.state)
          ? "transcript"
          : "agenda";
  const setTab = (next: Tab) => router.replace(`/meetings/${id}?tab=${next}`, { scroll: false });

  // Documents are viewed in the full-screen room, opened at the cited page.
  const showDoc = (filename: string, page = 1) =>
    router.push(`/meetings/${id}/room?doc=${encodeURIComponent(filename)}&page=${page}`);
  const scrollToSegment = (segment: TranscriptSegment | undefined) => {
    if (!segment) return;
    if (tab !== "transcript") router.replace(`/meetings/${id}?tab=transcript&at=${segment.start}`, { scroll: false });
    else document.getElementById(`segment-${segment.id}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
  };
  const citation = (e: Answer["evidence"][number]) => {
    if (e.kind === "transcript") scrollToSegment(segments.find((s) => s.start === e.start));
    else if (e.source) showDoc(e.source, e.page || 1);
  };

  const counts: Record<Tab, string | null> = {
    agenda: meeting.agenda.length ? String(meeting.agenda.length) : null,
    transcript: segments.length ? String(segments.length) : null,
    summary: meeting.summary ? (meeting.summary.approved ? "✓" : t("draft", "مسودة")) : null,
  };

  return (
    <>
      <Panel>
        <div className="flex flex-wrap items-center gap-3">
          <Link href="/dashboard" className="inline-flex items-center gap-1.5 text-sm font-medium text-muted hover:text-accent">
            <Icon name="back" width={16} height={16} className="rtl:rotate-180" />
            {t("Dashboard", "لوحة الاجتماعات")}
          </Link>
          <StatusBadge status={meeting.status} />
          <span className="ms-auto text-xs text-muted">
            {t("Join the call in Microsoft Teams; Full Sight adds captions, questions and minutes", "انضم إلى المكالمة عبر Microsoft Teams؛ يضيف Full Sight الترجمة والأسئلة والمحضر")}
          </span>
        </div>
        <h1 className="page-heading mt-5" dir="auto">{meeting.title}</h1>
        <ul className="mt-3 flex flex-wrap gap-x-6 gap-y-2 text-sm text-muted">
          <li className="flex items-center gap-2">
            <Icon name="clock" width={16} height={16} />
            {t(formatWhen(meeting, language))}
          </li>
          {meeting.place && (
            <li className="flex min-w-0 items-center gap-2" dir="auto">
              <Icon name="pin" width={16} height={16} />
              <span className="truncate">{meeting.place}</span>
            </li>
          )}
          <li className="flex items-center gap-2">
            <Icon name="user" width={16} height={16} />
            <span className="sr-only">{t("Organizer: ", "المنظم: ")}</span>
            {meeting.organizer}
          </li>
        </ul>
        {meeting.invitees.length > 0 && (
          <div className="mt-3 flex flex-wrap items-center gap-1.5">
            <span className="text-xs font-medium text-muted">{t("Invited", "المدعوون")}</span>
            {meeting.invitees.map((a) => (
              <span key={a} className={`rounded-full border px-2.5 py-0.5 text-xs ${meeting.declined_by.includes(a) ? "border-line text-muted line-through" : "border-line bg-canvas text-ink"}`}>
                {a}
              </span>
            ))}
          </div>
        )}
        <div className="mt-5 flex flex-wrap gap-2">
          {canEnter && (
            <Link
              href={`/meetings/${id}/room`}
              className="inline-flex items-center gap-2 rounded-lg bg-accent px-5 py-2.5 text-sm font-semibold text-accent-ink hover:brightness-110"
            >
              <Icon name="video" width={18} height={18} />
              {meeting.state === "ended" ? t("Open presentation", "فتح العرض") : t("Enter meeting room", "دخول غرفة الاجتماع")}
            </Link>
          )}
          {host && ["live", "paused"].includes(meeting.state) && (
            <Button
              variant="danger"
              disabled={!!busy}
              onClick={() => {
                if (confirm(t(
                  "End the meeting for everyone? Capture stops and draft summaries are generated.",
                  "إنهاء الاجتماع للجميع؟ سيتوقف الالتقاط وتُنشأ مسودات الملخصات.",
                )))
                  run("end", async () => {
                    await endMeeting(id);
                    setTab("summary");
                  });
              }}
            >
              {busy === "end" ? t("Ending & drafting summaries…", "جارٍ الإنهاء وإعداد الملخصات…") : t("End meeting", "إنهاء الاجتماع")}
            </Button>
          )}
          {host && ["prepared", "paused"].includes(meeting.state) && (
            <Button
              variant="secondary"
              onClick={() => {
                if (confirm(t("Cancel this meeting? Its records will be retained.", "إلغاء الاجتماع مع الاحتفاظ بسجلاته؟")))
                  run("cancel", () => api.cancelMeeting(id));
              }}
            >
              {t("Cancel meeting", "إلغاء الاجتماع")}
            </Button>
          )}
        </div>
      </Panel>
      {error && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">
          {error}
        </div>
      )}
      {busy && (
        <p role="status" className="flex items-center gap-2 text-sm text-muted">
          <Spinner className="text-accent" />
          {t("Working…", "جار التنفيذ…")}
        </p>
      )}
      {host && !meeting.confirmed && meeting.state === "prepared" && (
        <div role="status" className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
          <span>
            {t(
              "Draft — only you can see this meeting. Review the agenda below, then confirm to invite participants.",
              "مسودة — أنت فقط من يرى هذا الاجتماع. راجع جدول الأعمال أدناه ثم أكّد لدعوة المشاركين.",
            )}
          </span>
          <Button onClick={() => run("confirm", () => api.confirmMeeting(id))} disabled={!!busy}>
            {t("Confirm meeting", "تأكيد الاجتماع")}
          </Button>
        </div>
      )}
      {editable && (
        <Setup key={JSON.stringify([meeting.scheduled_start, meeting.invitees])} meeting={meeting} run={run} />
      )}

      <div role="tablist" aria-label={t("Meeting sections", "أقسام الاجتماع")} className="flex gap-1 overflow-x-auto rounded-xl border border-line bg-panel p-1.5">
        {([
          ["agenda", t("Agenda", "جدول الأعمال"), "list"],
          ["transcript", t("Transcript & questions", "النص والأسئلة"), "mic"],
          ["summary", t("Summary & follow-up", "الملخص والمتابعة"), "checklist"],
        ] as const).map(([key, label, icon]) => (
          <button
            key={key}
            role="tab"
            id={`tab-${key}`}
            aria-selected={tab === key}
            aria-controls={`panel-${key}`}
            onClick={() => setTab(key)}
            className="tab-button flex items-center gap-2"
          >
            <Icon name={icon} width={16} height={16} />
            {label}
            {counts[key] && <span className="rounded-full bg-canvas px-1.5 text-[11px] font-semibold text-muted">{counts[key]}</span>}
          </button>
        ))}
      </div>

      <div role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`} className="flex flex-col gap-6">
        {tab === "agenda" && (
          <Agenda meeting={meeting} editable={editable} run={run} showDoc={showDoc} canTrack={canTrack} />
        )}

        {tab === "transcript" && (
          <>
            <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
              <Transcript
                meeting={meeting}
                segments={segments}
                captionLang={captionLang}
                onLanguage={(value) => {
                  setCaptionLang(value);
                  run("language", () => loadTranscript(value));
                }}
                host={host}
                run={run}
                reload={() => loadTranscript(captionLang)}
                focusStart={at != null ? Number(at) : null}
              />
              <Chat id={id} citation={citation} />
            </div>
            {host && segments.some((s) => s.speaker) && (
              <Panel title={t("Speaker labels", "تسميات المتحدثين")}>
                <p className="mb-3 text-xs text-muted">
                  {t("Rename a detected speaker to the person's name.", "أعد تسمية المتحدث المكتشف باسم الشخص.")}
                </p>
                <div className="flex flex-wrap gap-2">
                  {[...new Set(segments.map((s) => s.speaker).filter(Boolean))].map((label) => (
                    <Button
                      key={label}
                      variant="secondary"
                      onClick={() => {
                        const name = prompt(
                          t("Display name for this speaker (organizer assertion)", "اسم المتحدث (تسمية من المنظم)"),
                          label!,
                        );
                        if (name) run("speaker", () => api.mapSpeaker(id, label!, name));
                      }}
                    >
                      <Icon name="user" width={14} height={14} />
                      {segments.find((s) => s.speaker === label)?.speaker_display || label}
                    </Button>
                  ))}
                </div>
              </Panel>
            )}
          </>
        )}

        {tab === "summary" && (
          <Summary
            key={JSON.stringify(meeting.summary)}
            meeting={meeting}
            host={host}
            run={run}
            busy={busy}
            language={language}
            jumpTo={(timestamp) => scrollToSegment(segments.find((s) => s.timestamp === timestamp))}
          />
        )}
      </div>
    </>
  );
}
