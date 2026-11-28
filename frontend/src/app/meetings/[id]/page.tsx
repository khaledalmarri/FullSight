"use client";

import { useParams, useRouter } from "next/navigation";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useI18n } from "@/lib/i18n";
import { useAsyncEffect } from "@/lib/useLoader";
import type {
  Answer,
  MeetingDetail,
  MeetingSummary,
  SummaryFlag,
  TranscriptSegment,
} from "@/lib/types";
import {
  Button,
  Panel,
  StatusBadge,
  Field,
  inputClass,
  formatWhen,
  ErrorState,
  PageSkeleton,
  Spinner,
} from "@/components/ui";
import { Icon } from "@/components/Icon";
import { AgendaRewrite } from "@/components/meeting/AgendaRewrite";
import { Chat } from "@/components/meeting/Chat";
import { endMeeting, type Run } from "@/components/meeting/run";

async function download(path: string, filename: string) {
  const url = URL.createObjectURL(await api.blob(path));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function MeetingPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const { user } = useAuth();
  const { t, language } = useI18n();
  const [meeting, setMeeting] = useState<MeetingDetail | null>(null);
  const [error, setError] = useState("");
  // 404/403 on the first load: the page shows a full message and stops polling.
  const [blocked, setBlocked] = useState<number | null>(null);
  const [busy, setBusy] = useState("");
  const [segments, setSegments] = useState<TranscriptSegment[]>([]);
  const [captionLang, setCaptionLang] = useState("original");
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
  const run: Run = async (label, action) => {
    setBusy(label);
    setError("");
    try {
      await action();
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy("");
    }
  };
  if (blocked === 404)
    return (
      <ErrorState
        title={t("Meeting not found", "الاجتماع غير موجود")}
        message={t(
          "This meeting may have been deleted, or the link is wrong.",
          "ربما حُذف هذا الاجتماع أو أن الرابط غير صحيح.",
        )}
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
      <ErrorState
        title={t("The meeting could not be loaded", "تعذر تحميل الاجتماع")}
        message={error}
      />
    ) : (
      <PageSkeleton label={t("Loading meeting…", "جار تحميل الاجتماع…")} />
    );
  const host = meeting.organizer === user?.account;
  const editable = host && meeting.state === "prepared";
  const canEnter = meeting.confirmed && meeting.state !== "cancelled";
  // Documents are viewed in the full-screen room, opened at the cited page.
  const showDoc = (filename: string, page = 1) =>
    router.push(`/meetings/${id}/room?doc=${encodeURIComponent(filename)}&page=${page}`);
  const citation = (e: Answer["evidence"][number]) => {
    if (e.kind === "transcript") {
      document
        .getElementById(
          `segment-${segments.find((s) => s.start === e.start)?.id}`,
        )
        ?.scrollIntoView({ behavior: "smooth", block: "center" });
    } else if (e.source) showDoc(e.source, e.page || 1);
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
            {t(
              "Calls remain in Microsoft Teams",
              "المكالمات عبر Microsoft Teams",
            )}
          </span>
        </div>
        <h1 className="page-heading mt-5" dir="auto">
          {meeting.title}
        </h1>
        <ul className="mt-3 flex flex-wrap gap-x-6 gap-y-2 text-sm text-muted">
          <li className="flex items-center gap-2">
            <Icon name="clock" width={16} height={16} />
            {formatWhen(meeting, language)}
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
              <span key={a} className="rounded-full border border-line bg-canvas px-2.5 py-0.5 text-xs text-ink">
                {a}
              </span>
            ))}
          </div>
        )}
        <div className="mt-4 flex flex-wrap gap-2">
          {canEnter && (
            <Link
              href={`/meetings/${id}/room`}
              className="inline-flex items-center gap-2 rounded-lg bg-accent px-5 py-2.5 text-sm font-semibold text-white hover:bg-[#0c5145]"
            >
              {meeting.state === "ended"
                ? t("Open presentation", "فتح العرض")
                : t("Enter meeting room", "دخول غرفة الاجتماع")}
            </Link>
          )}
          {host && ["live", "paused"].includes(meeting.state) && (
            <Button
              variant="danger"
              disabled={!!busy}
              onClick={() => {
                if (
                  confirm(
                    t(
                      "End the meeting for everyone? Capture stops and draft summaries are generated.",
                      "إنهاء الاجتماع للجميع؟ سيتوقف الالتقاط وتُنشأ مسودات الملخصات.",
                    ),
                  )
                )
                  run("end", () => endMeeting(id));
              }}
            >
              {busy === "end"
                ? t("Ending & drafting summaries…", "جارٍ الإنهاء وإعداد الملخصات…")
                : t("End meeting", "إنهاء الاجتماع")}
            </Button>
          )}
          {host && ["prepared", "paused"].includes(meeting.state) && (
            <Button
              variant="secondary"
              onClick={() => {
                if (
                  confirm(
                    t(
                      "Cancel this meeting? Its records will be retained.",
                      "إلغاء الاجتماع مع الاحتفاظ بسجلاته؟",
                    ),
                  )
                )
                  run("cancel", () => api.cancelMeeting(id));
              }}
            >
              {t("Cancel meeting", "إلغاء الاجتماع")}
            </Button>
          )}
        </div>
      </Panel>
      {error && (
        <div
          role="alert"
          className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800"
        >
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
      <nav aria-label={t("Meeting sections", "أقسام الاجتماع")} className="flex gap-1 overflow-x-auto rounded-xl border border-line bg-panel p-2">
        {[["meeting-agenda", t("Agenda", "جدول الأعمال")], ["meeting-transcript", t("Transcript & questions", "النص والأسئلة")], ["meeting-summary", t("Summary & follow-up", "الملخص والمتابعة")]].map(([anchor,label]) => <a key={anchor} href={`#${anchor}`} className="nav-link whitespace-nowrap py-2 text-xs">{label}</a>)}
      </nav>
      {editable && (
        <Setup
          key={JSON.stringify([meeting.scheduled_start, meeting.invitees])}
          meeting={meeting}
          run={run}
        />
      )}
      <div id="meeting-agenda" className="section-jump"><Agenda
        meeting={meeting}
        editable={editable}
        run={run}
        showDoc={showDoc}
      /></div>
      <div id="meeting-transcript" className="section-jump grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
        <Panel
          title={t("Transcript", "النص")}
          actions={
            <select
              aria-label={t("Transcript language", "لغة النص")}
              className={`${inputClass} max-w-44`}
              value={captionLang}
              onChange={(e) => {
                const value = e.target.value;
                setCaptionLang(value);
                run("language", () => loadTranscript(value));
              }}
            >
              <option value="original">{t("Original", "الأصلية")}</option>
              <option value="ar">العربية الفصحى</option>
              <option value="en">English</option>
            </select>
          }
        >
          <div className="max-h-96 overflow-y-auto rounded-lg bg-canvas p-3">
            {!segments.length && (
              <p className="text-sm text-muted">
                {t(
                  "Live captions appear in the meeting room; the transcript collects here.",
                  "تظهر التعليقات المباشرة في غرفة الاجتماع، ويُجمع النص هنا.",
                )}
              </p>
            )}
            {segments.map((seg) => (
              <div
                id={`segment-${seg.id}`}
                key={seg.id}
                className="group mb-2 rounded border-b border-line pb-2 text-sm"
              >
                <div className="flex gap-2 text-xs text-muted">
                  <span dir="ltr">{seg.timestamp}</span>
                  <span>{seg.speaker_display}</span>
                  {host && (
                    <button
                      className="ms-auto underline"
                      onClick={() => {
                        const text = prompt(
                          t("Correct original transcript", "تصحيح النص الأصلي"),
                          seg.text.original,
                        );
                        if (text?.trim())
                          run("correct", async () => {
                            await api.correctTranscript(id, seg.id, text);
                            await loadTranscript(captionLang);
                          });
                      }}
                    >
                      {t("Correct", "تصحيح")}
                    </button>
                  )}
                </div>
                <p dir="auto">
                  {seg.text[captionLang as keyof typeof seg.text] ||
                    seg.text.original}
                </p>
              </div>
            ))}
          </div>
        </Panel>
        <Chat id={id} citation={citation} />
      </div>
      <div id="meeting-summary" className="section-jump"><Summary
        key={JSON.stringify(meeting.summary)}
        meeting={meeting}
        host={host}
        run={run}
        language={language}
        jumpTo={(timestamp) =>
          document
            .getElementById(
              `segment-${segments.find((s) => s.timestamp === timestamp)?.id}`,
            )
            ?.scrollIntoView({ behavior: "smooth", block: "center" })
        }
      /></div>
      {host && segments.some((s) => s.speaker) && (
        <Panel title={t("Speaker labels", "تسميات المتحدثين")}>
          {[...new Set(segments.map((s) => s.speaker).filter(Boolean))].map(
            (label) => (
              <Button
                key={label}
                variant="secondary"
                onClick={() => {
                  const name = prompt(
                    t(
                      "Display name for this speaker (organizer assertion)",
                      "اسم المتحدث (تسمية من المنظم)",
                    ),
                    label!,
                  );
                  if (name)
                    run("speaker", () => api.mapSpeaker(id, label!, name));
                }}
              >
                {label}
              </Button>
            ),
          )}
        </Panel>
      )}
    </>
  );
}

function Setup({ meeting, run }: { meeting: MeetingDetail; run: Run }) {
  const { t } = useI18n();
  const [title, setTitle] = useState(meeting.title);
  const [invitees, setInvitees] = useState(meeting.invitees.join(", "));
  const local = (n: number | null) =>
    n
      ? new Date(n * 1000 - new Date(n * 1000).getTimezoneOffset() * 60000)
          .toISOString()
          .slice(0, 16)
      : "";
  const [start, setStart] = useState(local(meeting.scheduled_start));
  const [end, setEnd] = useState(local(meeting.scheduled_end));
  return (
    <details className="rounded-xl border border-line bg-panel p-4">
      <summary className="cursor-pointer font-medium">
        {t("Edit meeting setup & documents", "تعديل إعداد الاجتماع والمستندات")}
      </summary>
      <div className="mt-4 grid gap-3 md:grid-cols-2">
        <Field label={t("Title", "العنوان")}>
          <input
            className={inputClass}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
          />
        </Field>
        <Field
          label={t(
            "Invited accounts (comma separated)",
            "حسابات المدعوين (مفصولة بفواصل)",
          )}
        >
          <input
            className={inputClass}
            value={invitees}
            onChange={(e) => setInvitees(e.target.value)}
          />
        </Field>
        <Field label={t("Start", "البداية")}>
          <input
            type="datetime-local"
            className={inputClass}
            value={start}
            onChange={(e) => setStart(e.target.value)}
          />
        </Field>
        <Field label={t("End", "النهاية")}>
          <input
            type="datetime-local"
            className={inputClass}
            value={end}
            onChange={(e) => setEnd(e.target.value)}
          />
        </Field>
      </div>
      <Button
        className="my-3"
        onClick={() =>
          run("setup", () =>
            api.editMeeting(meeting.id, {
              title,
              invitees: invitees
                .split(",")
                .map((x) => x.trim())
                .filter(Boolean),
              scheduled_start: start ? new Date(start).getTime() / 1000 : null,
              scheduled_end: end ? new Date(end).getTime() / 1000 : null,
            }),
          )
        }
      >
        {t("Save setup", "حفظ الإعداد")}
      </Button>
      <div className="mt-4 grid gap-4 md:grid-cols-2">
        {(["main", "supporting"] as const).map((role) => {
          const docs = meeting.documents.filter((d) => d.role === role);
          return (
            <section key={role} className="rounded-lg border border-line p-3">
              <h3 className="text-sm font-semibold">
                {role === "main"
                  ? t("Main document", "المستند الرئيسي")
                  : t("Supporting documents", "المستندات الداعمة")}
              </h3>
              <p className="mb-2 text-xs text-muted">
                {role === "main"
                  ? t("Shown to everyone in the meeting room.", "يُعرض على الجميع في غرفة الاجتماع.")
                  : t("Used by the AI for questions; anyone can open them in the room.", "يستخدمها الذكاء الاصطناعي للأسئلة؛ ويمكن لأي مشارك فتحها في الغرفة.")}
              </p>
              <ul className="mb-2 space-y-1.5">
                {docs.length === 0 && (
                  <li className="text-xs text-muted">{t("None yet", "لا يوجد بعد")}</li>
                )}
                {docs.map((d) => (
                  <li key={d.filename} className="flex flex-wrap items-center gap-2 text-sm">
                    <span className="min-w-0 flex-1 truncate" dir="auto">{d.filename}</span>
                    <Button
                      variant="secondary"
                      onClick={() =>
                        run("role", () =>
                          api.setDocumentRole(meeting.id, d.filename, role === "main" ? "supporting" : "main"),
                        )
                      }
                    >
                      {role === "main"
                        ? t("Make supporting", "جعله داعماً")
                        : t("Make main", "جعله رئيسياً")}
                    </Button>
                    <Button
                      variant="danger"
                      onClick={() => run("remove", () => api.removeDocument(meeting.id, d.filename))}
                    >
                      {t("Remove", "إزالة")}
                    </Button>
                  </li>
                ))}
              </ul>
              <label className="inline-block cursor-pointer text-xs font-medium text-accent underline">
                {role === "main"
                  ? docs.length
                    ? t("Replace main document", "استبدال المستند الرئيسي")
                    : t("Upload main document", "رفع المستند الرئيسي")
                  : t("Add supporting documents", "إضافة مستندات داعمة")}
                <input
                  type="file"
                  multiple={role === "supporting"}
                  accept=".pdf,.docx,.pptx,.txt,.md"
                  className="sr-only"
                  onChange={(e) => {
                    const files = e.target.files;
                    if (files?.length)
                      run("upload", async () => {
                        const result = await api.uploadDocuments(meeting.id, files, role);
                        const errors = result.documents.filter((d) => d.error);
                        if (errors.length)
                          throw new Error(errors.map((d) => `${d.filename}: ${d.error}`).join("; "));
                      });
                    e.target.value = "";
                  }}
                />
              </label>
            </section>
          );
        })}
      </div>
    </details>
  );
}

function Agenda({
  meeting,
  editable,
  run,
  showDoc,
}: {
  meeting: MeetingDetail;
  editable: boolean;
  run: Run;
  showDoc: (f: string, p?: number) => void;
}) {
  const { t, language } = useI18n();
  const [previous, setPrevious] = useState<MeetingDetail | null>(null);
  const [choices, setChoices] = useState<{ id: string; title: string }[]>([]);
  const [selected, setSelected] = useState<number[]>([]);
  const [copyAgenda, setCopyAgenda] = useState(true);
  useEffect(() => {
    if (editable)
      api
        .listMeetings()
        .then((rows) => setChoices(rows.filter((m) => m.id !== meeting.id)))
        .catch(() => {});
  }, [editable, meeting.id]);
  return (
    <Panel
      title={t("Agenda", "جدول الأعمال")}
      actions={
        <span className="text-xs text-muted">
          {meeting.agenda_status === "approved"
            ? t("Approved", "معتمد")
            : meeting.agenda_status === "needs_review"
              ? t("Needs review", "يحتاج مراجعة")
              : t("Draft · organizer only", "مسودة · للمنظم فقط")}
        </span>
      }
    >
      {editable && (
        <div className="mb-3 flex flex-col gap-3">
          <div className="flex flex-wrap gap-2">
            <Button
              variant="secondary"
              onClick={() => run("agenda", () => api.buildAgenda(meeting.id))}
            >
              {meeting.agenda.length
                ? t("Regenerate agenda", "إعادة إنشاء جدول الأعمال")
                : t("Draft agenda from documents", "إعداد جدول الأعمال من المستندات")}
            </Button>
            <Button
              disabled={
                !meeting.agenda.length || meeting.agenda_status === "approved"
              }
              onClick={() => run("approve", () => api.approveAgenda(meeting.id))}
            >
              {t("Approve & share", "اعتماد ومشاركة")}
            </Button>
          </div>
          {meeting.agenda.length > 0 && (
            <AgendaRewrite
              onRewrite={(instruction) =>
                run("rewrite", () => api.rewriteAgenda(meeting.id, instruction))
              }
            />
          )}
        </div>
      )}
      {!meeting.agenda.length && (
        <p className="text-sm text-muted">
          {t(
            "An approved agenda will appear here for invited participants.",
            "سيظهر جدول الأعمال المعتمد هنا للمشاركين المدعوين.",
          )}
        </p>
      )}
      {meeting.agenda.map((item, index) => (
        <div className="mb-2 rounded border border-line p-3" key={item.id}>
          {editable ? (
            <div className="flex items-center gap-3">
              <span className="w-6 text-sm font-semibold text-muted">{index + 1}</span>
              <div className="grid flex-1 gap-2 md:grid-cols-2">
                {(["en", "ar"] as const).map((lang) => (
                  <input
                    key={lang}
                    dir={lang === "ar" ? "rtl" : "ltr"}
                    aria-label={`${lang} agenda title ${index + 1}`}
                    className={inputClass}
                    defaultValue={item[`title_${lang}`]}
                    onBlur={(e) => {
                      if (e.target.value !== item[`title_${lang}`])
                        run("edit", () =>
                          api.editAgenda(meeting.id, item.id, {
                            [`title_${lang}`]: e.target.value,
                          }),
                        );
                    }}
                  />
                ))}
              </div>
              <button
                aria-label={t("Remove item", "حذف البند")}
                title={t("Remove item", "حذف البند")}
                className="px-2 text-muted hover:text-red-700"
                onClick={() => run("remove", () => api.removeAgendaItem(meeting.id, item.id))}
              >
                ✕
              </button>
            </div>
          ) : (
            <h3 dir="auto" className="font-medium">
              <span className="me-2 text-muted">{index + 1}.</span>
              {language === "ar" ? item.title_ar : item.title_en}
            </h3>
          )}
          <div className="mt-2 flex flex-wrap gap-2">
            {item.citations.map((c) => {
              const doc = meeting.documents.find((d) =>
                c.startsWith(d.filename),
              );
              return (
                <button
                  key={c}
                  className="text-xs text-accent underline disabled:text-muted"
                  disabled={!doc}
                  onClick={() =>
                    showDoc(
                      doc!.filename,
                      Number(c.match(/(?:p\.|slide)\s*(\d+)/)?.[1] ?? 1),
                    )
                  }
                >
                  {c}
                </button>
              );
            })}
          </div>
        </div>
      ))}
      {editable && (
        <details className="mt-4">
          <summary className="cursor-pointer text-sm font-medium">
            {t(
              "Reuse a previous agenda or selected actions",
              "إعادة استخدام جدول سابق أو إجراءات مختارة",
            )}
          </summary>
          <select
            aria-label={t("Previous meeting", "الاجتماع السابق")}
            className={`${inputClass} mt-2`}
            value={previous?.id ?? ""}
            onChange={(e) => {
              setSelected([]);
              if (e.target.value)
                run("previous", async () =>
                  setPrevious(await api.getMeeting(e.target.value)),
                );
              else setPrevious(null);
            }}
          >
            <option value="">
              {t("Choose a previous meeting", "اختر اجتماعاً سابقاً")}
            </option>
            {choices.map((m) => (
              <option key={m.id} value={m.id}>
                {m.title}
              </option>
            ))}
          </select>
          {previous && (
            <>
              <p className="my-2 text-xs text-muted">
                {t(
                  "Select what to carry forward. Full Sight does not know whether actions are complete.",
                  "حدد ما تريد نقله. لا يتتبع Full Sight إتمام الإجراءات.",
                )}
              </p>
              <label className="block text-sm">
                <input
                  type="checkbox"
                  checked={copyAgenda}
                  onChange={(e) => setCopyAgenda(e.target.checked)}
                />{" "}
                {t("Include previous agenda", "تضمين جدول الأعمال السابق")}
              </label>
              {previous.summary?.approved &&
                previous.summary.actions.map((a, i) => (
                  <label key={i} className="my-2 block text-sm">
                    <input
                      type="checkbox"
                      checked={selected.includes(i)}
                      onChange={(e) =>
                        setSelected((old) =>
                          e.target.checked
                            ? [...old, i]
                            : old.filter((x) => x !== i),
                        )
                      }
                    />{" "}
                    {language === "ar" ? a.description_ar : a.description_en}
                  </label>
                ))}
              <Button
                className="mt-2"
                onClick={() =>
                  run("reuse", () =>
                    api.reuseAgenda(meeting.id, {
                      previous_id: previous.id,
                      include_agenda: copyAgenda,
                      action_indices: selected,
                    }),
                  )
                }
              >
                {t("Add to draft", "إضافة إلى المسودة")}
              </Button>
            </>
          )}
        </details>
      )}
    </Panel>
  );
}

const FLAG_TEXT: Record<SummaryFlag["code"], [string, string]> = {
  number_not_in_transcript: [
    "Number not found in what was said",
    "رقم غير موجود فيما قيل",
  ],
  number_not_at_citation: [
    "Number said elsewhere, not at the cited time",
    "الرقم قيل في موضع آخر، لا في الوقت المذكور",
  ],
  language_mismatch: [
    "Arabic and English state different numbers",
    "النسختان العربية والإنجليزية تذكران أرقامًا مختلفة",
  ],
  citation_not_found: [
    "Cited time matches no transcript segment",
    "الوقت المذكور لا يطابق أي مقطع من النص",
  ],
};

function Citations({
  stamps,
  jumpTo,
}: {
  stamps: string[] | undefined;
  jumpTo: (timestamp: string) => void;
}) {
  if (!stamps?.length) return null;
  return (
    <span className="ms-2 inline-flex flex-wrap gap-1 align-middle">
      {stamps.map((ts) => (
        <button
          key={ts}
          type="button"
          dir="ltr"
          className="rounded bg-accent-soft px-1.5 text-xs text-accent hover:underline"
          onClick={() => jumpTo(ts)}
        >
          {ts}
        </button>
      ))}
    </span>
  );
}

function Flags({
  flags,
  item,
  index,
  lang,
}: {
  flags: SummaryFlag[];
  item: SummaryFlag["item"];
  index: number;
  lang: "ar" | "en";
}) {
  const { t } = useI18n();
  const mine = flags.filter(
    (f) =>
      f.item === item &&
      f.index === index &&
      (f.language === lang || f.language === "both"),
  );
  if (!mine.length) return null;
  return (
    <span className="mt-1 block space-y-0.5">
      {mine.map((f, i) => (
        <span
          key={i}
          role="note"
          className="block rounded border border-amber-200 bg-amber-50 px-2 py-0.5 text-xs text-amber-900"
        >
          ⚠ {t(...FLAG_TEXT[f.code])}
          {f.values.length > 0 && (
            <span dir="ltr"> · {f.values.join(", ")}</span>
          )}
        </span>
      ))}
    </span>
  );
}

function Summary({
  meeting,
  host,
  run,
  language,
  jumpTo,
}: {
  meeting: MeetingDetail;
  host: boolean;
  run: Run;
  language: string;
  jumpTo: (timestamp: string) => void;
}) {
  const { t } = useI18n();
  const summary = meeting.summary;
  const [draft, setDraft] = useState<MeetingSummary | null>(summary);
  const [editing, setEditing] = useState(false);
  const lang = language === "ar" ? "ar" : "en";
  const flags = summary?.flags ?? [];
  return (
    <Panel
      title={t("Bilingual summaries & actions", "الملخصات والإجراءات باللغتين")}
    >
      {!summary && (
        <p className="text-sm text-muted">
          {t(
            "End the meeting to create drafts. Participants see approved summaries here.",
            "أنهِ الاجتماع لإنشاء المسودات. تظهر للمشاركين الملخصات المعتمدة هنا.",
          )}
        </p>
      )}
      {summary && (
        <>
          <p className="mb-3 text-xs text-muted">
            {summary.approved
              ? t("Approved", "معتمد")
              : t(
                  "Draft · review both languages before approval",
                  "مسودة · راجع اللغتين قبل الاعتماد",
                )}
          </p>
          {host && !summary.approved && flags.length > 0 && (
            <p
              role="status"
              className="mb-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900"
            >
              {t(
                `${flags.length} automatic check(s) need your review. Numbers and cited times were compared with the transcript; check each marked item before approving.`,
                `${flags.length} من الفحوص الآلية تحتاج إلى مراجعتك. قورنت الأرقام والأوقات المذكورة بالنص؛ راجع كل بند معلَّم قبل الاعتماد.`,
              )}
            </p>
          )}
          {editing && draft ? (
            <div className="grid gap-3 md:grid-cols-2">
              {(["en", "ar"] as const).map((l) => (
                <div key={l} dir={l === "ar" ? "rtl" : "ltr"}>
                  <h3 className="font-medium">
                    {l === "ar" ? "العربية" : "English"}
                  </h3>
                  {(["topics", "decisions"] as const).map((k) => (
                    <Field
                      key={k}
                      label={
                        k === "topics"
                          ? t(
                              "Discussion points (one per line)",
                              "نقاط النقاش (نقطة بكل سطر)",
                            )
                          : t(
                              "Decisions (one per line)",
                              "القرارات (قرار بكل سطر)",
                            )
                      }
                    >
                      <textarea
                        rows={5}
                        className={inputClass}
                        value={draft[`${k}_${l}`].join("\n")}
                        onChange={(e) =>
                          setDraft({
                            ...draft,
                            [`${k}_${l}`]: e.target.value.split("\n"),
                          })
                        }
                      />
                    </Field>
                  ))}
                </div>
              ))}
              <div className="md:col-span-2">
                {draft.actions.map((a, i) => (
                  <div
                    key={i}
                    className="mb-2 grid gap-2 rounded border border-line p-2 md:grid-cols-2"
                  >
                    {(
                      [
                        "description_en",
                        "description_ar",
                        "owner",
                        "due",
                      ] as const
                    ).map((k) => (
                      <Field
                        key={k}
                        label={
                          {
                            description_en: "English action",
                            description_ar: "الإجراء بالعربية",
                            owner: t("Owner", "المسؤول"),
                            due: t("Deadline", "الموعد"),
                          }[k]
                        }
                      >
                        <input
                          dir="auto"
                          className={inputClass}
                          value={a[k] ?? ""}
                          placeholder={t("Not specified", "غير محدد")}
                          onChange={(e) =>
                            setDraft({
                              ...draft,
                              actions: draft.actions.map((x, j) =>
                                j === i
                                  ? { ...x, [k]: e.target.value || null }
                                  : x,
                              ),
                            })
                          }
                        />
                      </Field>
                    ))}
                    <Button
                      variant="danger"
                      onClick={() =>
                        setDraft({
                          ...draft,
                          actions: draft.actions.filter((_, j) => j !== i),
                        })
                      }
                    >
                      {t("Remove action", "إزالة الإجراء")}
                    </Button>
                  </div>
                ))}
                <Button
                  variant="secondary"
                  onClick={() =>
                    setDraft({
                      ...draft,
                      actions: [
                        ...draft.actions,
                        {
                          description_en: "",
                          description_ar: "",
                          owner: null,
                          due: null,
                          citations: [],
                        },
                      ],
                    })
                  }
                >
                  {t("Add action", "إضافة إجراء")}
                </Button>
                <Button
                  className="ms-2"
                  onClick={() =>
                    run("save", () => api.editSummary(meeting.id, draft))
                  }
                >
                  {t(
                    "Save edits · requires reapproval",
                    "حفظ التعديلات · يتطلب إعادة الاعتماد",
                  )}
                </Button>
              </div>
            </div>
          ) : (
            <>
              <h3 className="font-medium">
                {t("Discussion points", "نقاط النقاش")}
              </h3>
              <ul className="mb-3 list-disc ps-5 text-sm">
                {summary[`topics_${lang}`].map((v, i) => (
                  <li key={i} dir="auto">
                    {v}
                  </li>
                ))}
              </ul>
              <h3 className="font-medium">{t("Decisions", "القرارات")}</h3>
              <ul className="mb-3 list-disc ps-5 text-sm">
                {summary[`decisions_${lang}`].map((v, i) => (
                  <li key={i} dir="auto">
                    {v}
                    <Citations
                      stamps={summary.decision_citations?.[i]}
                      jumpTo={jumpTo}
                    />
                    <Flags flags={flags} item="decision" index={i} lang={lang} />
                  </li>
                ))}
              </ul>
              <h3 className="font-medium">{t("Action items", "بنود العمل")}</h3>
              {summary.actions.map((a, i) => (
                <div
                  key={i}
                  className="my-2 rounded border border-line p-3 text-sm"
                >
                  <p dir="auto">
                    {a[`description_${lang}`]}
                    <Citations stamps={a.citations} jumpTo={jumpTo} />
                  </p>
                  <p className="text-xs text-muted">
                    {t("Owner", "المسؤول")}:{" "}
                    {a.owner || t("Not specified", "غير محدد")} ·{" "}
                    {t("Deadline", "الموعد")}:{" "}
                    {a.due || t("Not specified", "غير محدد")}
                  </p>
                  <Flags flags={flags} item="action" index={i} lang={lang} />
                </div>
              ))}
              <Button
                variant="secondary"
                onClick={() =>
                  run("copy", () =>
                    navigator.clipboard.writeText(
                      summary.actions
                        .map(
                          (a) =>
                            `${a[`description_${lang}`]} | ${a.owner || t("Not specified", "غير محدد")} | ${a.due || t("Not specified", "غير محدد")}`,
                        )
                        .join("\n"),
                    ),
                  )
                }
              >
                {t("Copy actions", "نسخ الإجراءات")}
              </Button>
            </>
          )}
          <div className="mt-4 flex flex-wrap gap-2">
            {host && (
              <>
                <Button
                  variant="secondary"
                  onClick={() => setEditing(!editing)}
                >
                  {editing
                    ? t("Close editor", "إغلاق المحرر")
                    : t("Edit both summaries", "تحرير الملخصين")}
                </Button>
                <Button
                  disabled={summary.approved || editing}
                  onClick={() =>
                    run("approve", () => api.approveSummary(meeting.id, ""))
                  }
                >
                  {t("Approve summaries", "اعتماد الملخصات")}
                </Button>
                <Button
                  variant="secondary"
                  disabled={!summary.approved}
                  onClick={() =>
                    run("audio", () => api.synthesiseSummary(meeting.id))
                  }
                >
                  {t("Generate approved audio", "إنشاء الصوت المعتمد")}
                </Button>
              </>
            )}
            {summary.approved &&
              (["en", "ar"] as const).map((l) => (
                <div key={l} className="flex gap-2">
                  <Button
                    variant="secondary"
                    onClick={() =>
                      run("pdf", () =>
                        download(
                          `/api/sessions/${meeting.id}/summary/pdf?language=${l}`,
                          `summary-${l}.pdf`,
                        ),
                      )
                    }
                  >
                    {l === "ar" ? "PDF عربي" : "English PDF"}
                  </Button>
                  {summary[`audio_${l}`] && (
                    <Button
                      variant="secondary"
                      onClick={() =>
                        run("mp3", () =>
                          download(
                            `/api/audio/${encodeURIComponent(summary[`audio_${l}`]!)}`,
                            `summary-${l}.mp3`,
                          ),
                        )
                      }
                    >
                      {l === "ar" ? "MP3 عربي" : "English MP3"}
                    </Button>
                  )}
                </div>
              ))}
          </div>
        </>
      )}
      {host && meeting.state === "ended" && (
        <Button
          className="mt-3"
          variant="secondary"
          onClick={() => run("summary", () => api.buildSummary(meeting.id))}
        >
          {t("Regenerate draft summaries", "إعادة إنشاء مسودات الملخصات")}
        </Button>
      )}
    </Panel>
  );
}
