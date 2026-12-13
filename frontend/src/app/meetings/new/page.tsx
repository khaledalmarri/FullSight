"use client";

/**
 * Scheduling a meeting, as its own page: details and documents first, then the
 * agenda the model drafts from those documents.
 *
 * Documents come in two kinds. The main document is the one shown to everyone
 * in the meeting room; supporting documents are read by the AI to answer
 * participants' questions and stay off the shared screen unless someone opens
 * them. With any documents attached, the meeting is created as a private draft,
 * the documents are read, and a short-title agenda is drafted. The organizer edits
 * it by hand or asks the AI to rewrite it, and only "Confirm meeting" publishes
 * the meeting to invitees with that agenda approved. "Discard" cancels the
 * draft. Without documents there is nothing to review, so it is created directly.
 */

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { useAsyncEffect } from "@/lib/useLoader";
import type { AgendaItem, DirectoryUser, Team } from "@/lib/types";
import { Button, Field, Panel, inputClass } from "@/components/ui";
import { AgendaRewrite } from "@/components/meeting/AgendaRewrite";

type Step = "details" | "preparing" | "agenda";
const ACCEPT = [".pdf", ".docx", ".pptx", ".txt", ".md"];

export default function NewMeetingPage() {
  return (
    <Suspense fallback={null}>
      <NewMeeting />
    </Suspense>
  );
}

function NewMeeting() {
  const router = useRouter();
  const query = useSearchParams();
  const { t } = useI18n();

  const [title, setTitle] = useState("");
  const [date, setDate] = useState(query.get("date") ?? "");
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [place, setPlace] = useState("");
  const [directory, setDirectory] = useState<DirectoryUser[] | null>(null);
  const [teams, setTeams] = useState<Team[]>([]);
  const [teamId, setTeamId] = useState("");
  const [invitees, setInvitees] = useState<Set<string>>(new Set());
  const [mainFile, setMainFile] = useState<File | null>(null);
  const [supportFiles, setSupportFiles] = useState<File[]>([]);
  const files = mainFile ? [mainFile, ...supportFiles] : supportFiles;

  const [step, setStep] = useState<Step>("details");
  const [draftId, setDraftId] = useState<string | null>(null);
  const [progress, setProgress] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [agendaFailed, setAgendaFailed] = useState(false);
  const [saved, setSaved] = useState<AgendaItem[]>([]);
  const [agenda, setAgenda] = useState<AgendaItem[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useAsyncEffect(async (isCurrent) => {
    const [users, teamList] = await Promise.all([
      api.listInvitees().catch(() => [] as DirectoryUser[]),
      api.listTeams().catch(() => [] as Team[]),
    ]);
    if (!isCurrent()) return;
    const eligible = users.filter((user) => !user.is_admin);
    setDirectory(eligible);
    const accounts = new Set(eligible.map((user) => user.account));
    setTeams(
      teamList
        .map((team) => ({ ...team, members: team.members.filter((m) => accounts.has(m.account)) }))
        .filter((team) => team.members.length > 0),
    );
  }, []);

  const toEpoch = (d: string, time: string): number | null => {
    if (!d || !time) return null;
    const parsed = new Date(`${d}T${time}`);
    return Number.isNaN(parsed.getTime()) ? null : parsed.getTime() / 1000;
  };

  const meetingBody = () => {
    const scheduledStart = toEpoch(date, start || "09:00");
    let scheduledEnd = toEpoch(date, end);
    if (scheduledEnd != null && scheduledStart != null && scheduledEnd <= scheduledStart) {
      scheduledEnd = null; // a malformed end is dropped, not shown as negative
    }
    return {
      title: title.trim() || "Untitled meeting",
      scheduled_start: date ? scheduledStart : null,
      scheduled_end: date ? scheduledEnd : null,
      place: place.trim() || null,
      invitees: [...invitees],
      // The backend expands a team into its members.
      team_id: teamId || null,
    };
  };

  const accepted = (list: FileList | null) =>
    Array.from(list ?? []).filter((f) => ACCEPT.some((ext) => f.name.toLowerCase().endsWith(ext)));

  const chooseMain = (list: FileList | null) => {
    const file = accepted(list)[0];
    if (!file) return;
    setMainFile(file);
    // One file cannot be both: the main copy wins.
    setSupportFiles((old) => old.filter((o) => o.name !== file.name));
  };

  const addSupporting = (list: FileList | null) => {
    const add = accepted(list).filter((f) => f.name !== mainFile?.name);
    setSupportFiles((old) => [...old, ...add.filter((f) => !old.some((o) => o.name === f.name))]);
  };

  const showAgenda = (items: AgendaItem[]) => {
    setSaved(items);
    setAgenda(items);
  };

  const generateAgenda = async (id: string) => {
    setAgendaFailed(false);
    setError(null);
    setStep("preparing");
    setProgress(t("Drafting the agenda from your documents…", "جارٍ إعداد جدول الأعمال من المستندات…"));
    try {
      showAgenda((await api.buildAgenda(id)).agenda);
    } catch (err) {
      setAgendaFailed(true);
      setError(`${t("The agenda could not be drafted", "تعذر إعداد جدول الأعمال")}: ${(err as Error).message}`);
    }
    setStep("agenda");
  };

  const submit = async () => {
    setBusy(true);
    setError(null);
    let createdId: string | null = null;
    try {
      if (files.length === 0) {
        const meeting = await api.createMeeting(meetingBody());
        router.push(`/meetings/${meeting.id}`);
        return;
      }
      const meeting = await api.createMeeting({ ...meetingBody(), draft: true });
      createdId = meeting.id;
      setDraftId(meeting.id);
      setStep("preparing");
      setProgress(t(`Reading ${files.length} document${files.length > 1 ? "s" : ""}…`, `جارٍ قراءة ${files.length} من المستندات…`));
      const results = [];
      if (mainFile) results.push(...(await api.uploadDocuments(meeting.id, [mainFile], "main")).documents);
      if (supportFiles.length)
        results.push(...(await api.uploadDocuments(meeting.id, supportFiles, "supporting")).documents);
      const failed = results.filter((d) => d.error);
      if (failed.length === results.length) {
        setStep("agenda");
        setAgendaFailed(true);
        setError(t("None of the documents could be read: ", "تعذرت قراءة جميع المستندات: ") + failed.map((d) => `${d.filename} (${d.error})`).join(", "));
        return;
      }
      setNotice(
        failed.length
          ? t(`Skipped ${failed.length} unreadable file(s): `, `تم تخطي ${failed.length} ملف(ات) تعذرت قراءتها: `) + failed.map((d) => d.filename).join(", ")
          : null,
      );
      await generateAgenda(meeting.id);
    } catch (err) {
      setError((err as Error).message);
      if (createdId) setAgendaFailed(true);
      setStep(createdId ? "agenda" : "details");
    } finally {
      setBusy(false);
    }
  };

  // Hand edits are saved before the AI sees the agenda, and before confirming.
  const saveEdits = async (id: string) => {
    for (const item of agenda) {
      const before = saved.find((g) => g.id === item.id);
      const changes = Object.fromEntries(
        (["title_en", "title_ar"] as const).filter((f) => item[f] !== before?.[f]).map((f) => [f, item[f]]),
      );
      if (Object.keys(changes).length) await api.editAgenda(id, item.id, changes);
    }
    setSaved(agenda);
  };

  const rewrite = async (instruction: string) => {
    if (!draftId) return;
    setError(null);
    try {
      await saveEdits(draftId);
      showAgenda((await api.rewriteAgenda(draftId, instruction)).agenda);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const removeItem = async (itemId: string) => {
    if (!draftId) return;
    setAgenda((items) => items.filter((i) => i.id !== itemId));
    setSaved((items) => items.filter((i) => i.id !== itemId));
    await api.removeAgendaItem(draftId, itemId).catch((err) => setError((err as Error).message));
  };

  const regenerate = async () => {
    if (!draftId) return;
    setBusy(true);
    await generateAgenda(draftId);
    setBusy(false);
  };

  const confirm = async () => {
    if (!draftId) return;
    setBusy(true);
    setError(null);
    try {
      await saveEdits(draftId);
      await api.confirmMeeting(draftId);
      router.push(`/meetings/${draftId}`);
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  };

  const discard = async () => {
    if (draftId) await api.cancelMeeting(draftId).catch(() => undefined);
    router.push("/dashboard");
  };

  const editItem = (id: string, field: "title_en" | "title_ar", value: string) =>
    setAgenda((items) => items.map((item) => (item.id === id ? { ...item, [field]: value } : item)));

  const toggle = (account: string) =>
    setInvitees((prev) => {
      const next = new Set(prev);
      if (next.has(account)) next.delete(account);
      else next.add(account);
      return next;
    });

  const steps = [
    t("Details & documents", "التفاصيل والمستندات"),
    t("Agenda", "جدول الأعمال"),
    t("Confirm", "التأكيد"),
  ];
  const current = step === "details" ? 0 : 1;

  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <Link href="/dashboard" className="text-sm text-muted hover:text-accent">
            {t("← Dashboard", "لوحة الاجتماعات ←")}
          </Link>
          <h1 className="page-heading mt-2">{t("New meeting", "اجتماع جديد")}</h1>
        </div>
        <ol className="flex items-center gap-2 text-xs">
          {steps.map((label, i) => (
            <li key={label} className="flex items-center gap-2">
              <span
                className={`flex h-6 w-6 items-center justify-center rounded-full font-semibold ${i <= current ? "bg-accent text-white" : "border border-line text-muted"}`}
              >
                {i + 1}
              </span>
              <span className={i <= current ? "font-medium" : "text-muted"}>{label}</span>
              {i < steps.length - 1 && <span className="mx-1 h-px w-6 bg-line" />}
            </li>
          ))}
        </ol>
      </div>

      {error && (
        <p role="alert" className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
          {error}
        </p>
      )}

      {step === "details" && (
        <>
          <Panel title={t("Details", "التفاصيل")}>
            <div className="flex flex-col gap-3">
              <Field label={t("Title", "العنوان")}>
                <input
                  className={inputClass}
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder={t("Policy review", "مراجعة السياسة")}
                  autoFocus
                  dir="auto"
                />
              </Field>
              <div className="grid gap-3 sm:grid-cols-3">
                <Field label={t("Date", "التاريخ")}>
                  <input type="date" className={inputClass} value={date} onChange={(e) => setDate(e.target.value)} />
                </Field>
                <Field label={t("Start", "البداية")}>
                  <input type="time" className={inputClass} value={start} onChange={(e) => setStart(e.target.value)} />
                </Field>
                <Field label={t("End", "النهاية")}>
                  <input type="time" className={inputClass} value={end} onChange={(e) => setEnd(e.target.value)} />
                </Field>
              </div>
              <p className="text-xs text-muted">
                {t("Leave the date empty for a meeting without a fixed time.", "اترك التاريخ فارغاً لاجتماع دون موعد محدد.")}
              </p>
              <Field label={t("Place", "المكان")}>
                <input
                  className={inputClass}
                  value={place}
                  onChange={(e) => setPlace(e.target.value)}
                  placeholder={t("Microsoft Teams meeting link or room", "رابط اجتماع Microsoft Teams أو القاعة")}
                />
              </Field>
            </div>
          </Panel>

          <Panel title={t("People", "المشاركون")}>
            <div className="flex flex-col gap-3">
              <Field
                label={t("Schedule for a team", "جدولة لفريق")}
                hint={t("Eligible team members are invited automatically. You can add extra people below.", "تتم دعوة أعضاء الفريق المؤهلين تلقائياً. يمكنك إضافة أشخاص آخرين أدناه.")}
              >
                <select className={inputClass} value={teamId} onChange={(e) => setTeamId(e.target.value)}>
                  <option value="">{t("No team — pick people individually", "بدون فريق — اختر الأشخاص")}</option>
                  {teams.map((team) => (
                    <option key={team.id} value={team.id}>
                      {team.name} ({team.members.length})
                    </option>
                  ))}
                </select>
              </Field>
              <Field
                group
                label={t("Invite people individually", "دعوة أشخاص")}
                hint={t("Only the organizer and invited accounts can access this meeting and its records.", "يستطيع المنظم والمدعوون فقط الوصول إلى الاجتماع وسجلاته.")}
              >
                <div className="grid max-h-48 gap-1.5 overflow-y-auto rounded-md border border-line bg-canvas p-2 sm:grid-cols-2">
                  {directory === null && <span className="text-xs text-muted">{t("Loading…", "جار التحميل…")}</span>}
                  {directory?.length === 0 && (
                    <span className="text-xs text-muted">
                      {t("No eligible people to invite yet. Add member accounts in Administration.", "لا يوجد أشخاص مؤهلون للدعوة بعد. أضف حسابات أعضاء من الإدارة.")}
                    </span>
                  )}
                  {directory?.map((u) => (
                    <label key={u.id} className="flex items-center gap-2 text-sm">
                      <input type="checkbox" checked={invitees.has(u.account)} onChange={() => toggle(u.account)} />
                      <span className="font-medium">{u.name}</span>
                      <span className="truncate text-xs text-muted">{u.account}</span>
                    </label>
                  ))}
                </div>
              </Field>
            </div>
          </Panel>

          <Panel title={t("Documents", "المستندات")}>
            <div className="grid gap-4 md:grid-cols-2">
              <DropZone
                title={t("Main document", "المستند الرئيسي")}
                hint={t("Shown to everyone in the meeting room. One file.", "يُعرض على الجميع في غرفة الاجتماع. ملف واحد.")}
                files={mainFile ? [mainFile] : []}
                onAdd={chooseMain}
                onRemove={() => setMainFile(null)}
              />
              <DropZone
                multiple
                title={t("Supporting documents", "المستندات الداعمة")}
                hint={t("Used by the AI to answer questions. Anyone can open them during the meeting; they are not shown by default.", "يستخدمها الذكاء الاصطناعي للإجابة عن الأسئلة. يمكن لأي مشارك فتحها أثناء الاجتماع، ولا تُعرض تلقائياً.")}
                files={supportFiles}
                onAdd={addSupporting}
                onRemove={(f) => setSupportFiles((old) => old.filter((o) => o !== f))}
              />
            </div>
            <p className="mt-3 text-xs text-muted">
              {t(
                "An agenda is drafted from all the documents for you to review before the meeting is confirmed.",
                "يتم إعداد جدول أعمال من جميع المستندات لتراجعه قبل تأكيد الاجتماع.",
              )}
            </p>
          </Panel>

          <div className="flex justify-end gap-2">
            <Button variant="secondary" onClick={() => router.push("/dashboard")} disabled={busy}>
              {t("Cancel", "إلغاء")}
            </Button>
            <Button onClick={submit} disabled={busy}>
              {busy
                ? t("Creating…", "جارٍ الإنشاء…")
                : files.length
                  ? t("Next: draft agenda →", "التالي: إعداد جدول الأعمال ←")
                  : t("Create meeting", "إنشاء الاجتماع")}
            </Button>
          </div>
        </>
      )}

      {step === "preparing" && (
        <Panel>
          <div role="status" className="flex flex-col items-center gap-3 py-16 text-center">
            <span className="h-10 w-10 animate-spin rounded-full border-2 border-line border-t-accent" />
            <p className="font-medium">{progress}</p>
            <p className="text-sm text-muted">
              {t("This usually takes under a minute. The meeting stays a private draft until you confirm it.", "يستغرق ذلك عادة أقل من دقيقة. يبقى الاجتماع مسودة خاصة حتى تؤكده.")}
            </p>
            <Button variant="secondary" onClick={discard}>
              {t("Discard draft", "تجاهل المسودة")}
            </Button>
          </div>
        </Panel>
      )}

      {step === "agenda" && (
        <>
          <Panel
            title={t("Review the agenda", "راجع جدول الأعمال")}
            actions={<span className="text-xs text-muted">{t("Visible to participants after you confirm", "يظهر للمشاركين بعد التأكيد")}</span>}
          >
            <div className="flex flex-col gap-3">
              {notice && (
                <p className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">{notice}</p>
              )}
              {!agendaFailed && agenda.length === 0 && (
                <p className="text-sm text-muted">
                  {t("No agenda topics were found in the documents.", "لم يتم العثور على موضوعات في المستندات.")}
                </p>
              )}
              {agenda.map((item, index) => (
                <div key={item.id} className="flex items-center gap-3 rounded-md border border-line p-2.5">
                  <span className="w-6 text-center text-sm font-semibold text-muted">{index + 1}</span>
                  <div className="grid flex-1 gap-2 md:grid-cols-2">
                    <input
                      dir="ltr"
                      aria-label={`English agenda title ${index + 1}`}
                      className={inputClass}
                      value={item.title_en}
                      onChange={(e) => editItem(item.id, "title_en", e.target.value)}
                    />
                    <input
                      dir="rtl"
                      aria-label={`Arabic agenda title ${index + 1}`}
                      className={inputClass}
                      value={item.title_ar}
                      onChange={(e) => editItem(item.id, "title_ar", e.target.value)}
                    />
                  </div>
                  <button
                    aria-label={t("Remove item", "حذف البند")}
                    title={t("Remove item", "حذف البند")}
                    className="px-2 text-muted hover:text-red-700"
                    onClick={() => removeItem(item.id)}
                  >
                    ✕
                  </button>
                </div>
              ))}
              {!agendaFailed && (
                <AgendaRewrite onRewrite={rewrite} disabled={busy} />
              )}
            </div>
          </Panel>
          <div className="flex flex-wrap justify-end gap-2">
            <Button variant="secondary" onClick={discard} disabled={busy}>
              {t("Discard draft", "تجاهل المسودة")}
            </Button>
            <Button variant="secondary" onClick={regenerate} disabled={busy}>
              {agendaFailed ? t("Try again", "إعادة المحاولة") : t("Regenerate", "إعادة الإنشاء")}
            </Button>
            <Button onClick={confirm} disabled={busy}>
              {busy
                ? t("Confirming…", "جارٍ التأكيد…")
                : agenda.length
                  ? t("Confirm meeting", "تأكيد الاجتماع")
                  : t("Confirm without agenda", "تأكيد دون جدول أعمال")}
            </Button>
          </div>
        </>
      )}
    </div>
  );
}

function DropZone({
  title,
  hint,
  files,
  multiple = false,
  onAdd,
  onRemove,
}: {
  title: string;
  hint: string;
  files: File[];
  multiple?: boolean;
  onAdd: (list: FileList | null) => void;
  onRemove: (file: File) => void;
}) {
  const { t } = useI18n();
  const [dragging, setDragging] = useState(false);
  const full = !multiple && files.length > 0;
  return (
    <div className="flex flex-col gap-2">
      {/* Fixed height so side-by-side drop zones line up whatever the hint length. */}
      <div className="md:min-h-[3.5rem]">
        <h3 className="text-sm font-semibold">{title}</h3>
        <p className="text-xs text-muted">{hint}</p>
      </div>
      <label
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          onAdd(e.dataTransfer.files);
        }}
        className={`flex cursor-pointer flex-col items-center gap-1 rounded-xl border-2 border-dashed px-4 py-6 text-center transition-colors ${dragging ? "border-accent bg-accent-soft" : "border-line hover:border-accent"}`}
      >
        <span className="text-sm font-medium">
          {full
            ? t("Drop or click to replace", "أفلت أو انقر للاستبدال")
            : t("Drop files here or click to choose", "أفلت الملفات هنا أو انقر للاختيار")}
        </span>
        <span className="text-xs text-muted">PDF, Word, PowerPoint, TXT, Markdown</span>
        <input
          type="file"
          multiple={multiple}
          accept={ACCEPT.join(",")}
          className="sr-only"
          onChange={(e) => {
            onAdd(e.target.files);
            e.target.value = "";
          }}
        />
      </label>
      {files.length > 0 && (
        <ul className="flex flex-col gap-1.5">
          {files.map((f) => (
            <li key={f.name} className="flex items-center gap-2 rounded-md border border-line px-3 py-2 text-sm">
              <span className="truncate" dir="auto">{f.name}</span>
              <span className="text-xs text-muted">{Math.max(1, Math.round(f.size / 1024))} KB</span>
              <button
                className="ms-auto text-xs text-muted underline hover:text-red-700"
                onClick={() => onRemove(f)}
              >
                {t("Remove", "إزالة")}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
