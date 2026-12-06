"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { MeetingDetail } from "@/lib/types";
import { Button, Field, inputClass } from "@/components/ui";
import type { Run } from "./run";

/** Organizer-only, before capture: edit time, people and documents. */
export function Setup({ meeting, run }: { meeting: MeetingDetail; run: Run }) {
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
