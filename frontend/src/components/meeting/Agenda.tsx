"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { MeetingDetail } from "@/lib/types";
import { Button, Panel, inputClass } from "@/components/ui";
import { Icon } from "@/components/Icon";
import { AgendaRewrite } from "./AgendaRewrite";
import type { Run } from "./run";

export function Agenda({
  meeting,
  editable,
  run,
  showDoc,
  canTrack = false,
}: {
  meeting: MeetingDetail;
  editable: boolean;
  run: Run;
  showDoc: (f: string, p?: number) => void;
  /** Organizer during or after the meeting: tick items off as they are covered. */
  canTrack?: boolean;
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
      {!editable && meeting.agenda.length > 0 && meeting.agenda.some((a) => a.covered) && (
        <div className="mb-4">
          <div className="mb-1.5 flex justify-between text-xs text-muted">
            <span>{t("Progress", "التقدم")}</span>
            <span className="tabular-nums">
              {meeting.agenda.filter((a) => a.covered).length} / {meeting.agenda.length}
            </span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-canvas">
            <div
              className="h-full rounded-full bg-accent transition-[width]"
              style={{ width: `${(100 * meeting.agenda.filter((a) => a.covered).length) / meeting.agenda.length}%` }}
            />
          </div>
        </div>
      )}
      {meeting.agenda.map((item, index) => (
        <div className={`mb-2 rounded-lg border p-3 ${item.covered && !editable ? "border-accent/30 bg-accent-soft/40" : "border-line"}`} key={item.id}>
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
            <div className="flex items-start gap-3">
              {canTrack ? (
                <input
                  type="checkbox"
                  checked={!!item.covered}
                  onChange={() => run("covered", () => api.setAgendaCovered(meeting.id, item.id, !item.covered))}
                  aria-label={t("Covered", "تمت مناقشته")}
                  className="mt-1 h-4 w-4 shrink-0 accent-[var(--color-accent)]"
                />
              ) : item.covered ? (
                <Icon name="check" width={18} height={18} className="mt-0.5 shrink-0 text-accent" />
              ) : null}
              <h3 dir="auto" className={`font-medium ${item.covered ? "text-muted" : ""}`}>
                <span className="me-2 text-muted">{index + 1}.</span>
                {language === "ar" ? item.title_ar : item.title_en}
              </h3>
            </div>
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
