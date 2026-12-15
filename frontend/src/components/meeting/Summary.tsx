"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { MeetingDetail, MeetingSummary, SummaryFlag } from "@/lib/types";
import { Button, Field, Panel, inputClass } from "@/components/ui";
import { Icon } from "@/components/Icon";
import { AudioPlayer } from "./AudioPlayer";
import { download, openPdf } from "./download";
import type { Run } from "./run";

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

export function Summary({
  meeting,
  host,
  run,
  busy = "",
  language,
  jumpTo,
}: {
  meeting: MeetingDetail;
  host: boolean;
  run: Run;
  busy?: string;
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
          {meeting.state === "cancelled"
            ? t(
                "This meeting was cancelled, so there is no summary.",
                "أُلغي هذا الاجتماع، لذلك لا يوجد ملخص.",
              )
            : t(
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
                  <Field label={t("Summary paragraph", "فقرة الملخص")}>
                    <textarea
                      rows={4}
                      className={inputClass}
                      value={draft[`overview_${l}`] ?? ""}
                      onChange={(e) =>
                        setDraft({ ...draft, [`overview_${l}`]: e.target.value })
                      }
                    />
                  </Field>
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
                  <Field
                    label={t(
                      "Detail for each discussion point (one per line, same order)",
                      "تفاصيل كل نقطة نقاش (سطر لكل نقطة، بالترتيب نفسه)",
                    )}
                  >
                    <textarea
                      rows={6}
                      className={inputClass}
                      value={(draft[`topic_details_${l}`] ?? []).join("\n")}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          [`topic_details_${l}`]: e.target.value.split("\n"),
                        })
                      }
                    />
                  </Field>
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
                        "due_en",
                        "due_ar",
                      ] as const
                    ).map((k) => (
                      <Field
                        key={k}
                        label={
                          {
                            description_en: "English action",
                            description_ar: "الإجراء بالعربية",
                            owner: t("Owner", "المسؤول"),
                            due_en: t("Deadline (English)", "الموعد بالإنجليزية"),
                            due_ar: t("Deadline (Arabic)", "الموعد بالعربية"),
                          }[k]
                        }
                      >
                        <input
                          dir="auto"
                          className={inputClass}
                          value={
                            (k === "due_en" || k === "due_ar"
                              ? (a[k] ?? a.due)
                              : a[k]) ?? ""
                          }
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
                          due_en: null,
                          due_ar: null,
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
              {summary[`overview_${lang}`] && (
                <>
                  <h3 className="font-medium">{t("Summary", "الملخص")}</h3>
                  <p dir="auto" className="mb-3 text-sm leading-relaxed">
                    {summary[`overview_${lang}`]}
                  </p>
                </>
              )}
              <h3 className="font-medium">
                {t("Discussion points", "نقاط النقاش")}
              </h3>
              <ul className="mb-3 list-disc ps-5 text-sm">
                {summary[`topics_${lang}`].map((v, i) => (
                  <li key={i} dir="auto" className="mb-1">
                    <span className="font-medium">{v}</span>
                    {summary[`topic_details_${lang}`]?.[i] && (
                      <p className="text-muted">
                        {summary[`topic_details_${lang}`]?.[i]}
                      </p>
                    )}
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
                  className={`my-2 flex items-start gap-3 rounded-lg border border-line p-3 text-sm ${a.done ? "opacity-60" : ""}`}
                >
                  {summary.approved && (
                    <input
                      type="checkbox"
                      checked={!!a.done}
                      onChange={() => run(a.done ? "reopen" : "done", () => api.setActionDone(meeting.id, i, !a.done))}
                      aria-label={t("Done", "منجز")}
                      className="mt-0.5 h-4 w-4 shrink-0 accent-[var(--color-accent)]"
                    />
                  )}
                  <div className="min-w-0 flex-1">
                  <p dir="auto" className={a.done ? "line-through" : ""}>
                    {a[`description_${lang}`]}
                    <Citations stamps={a.citations} jumpTo={jumpTo} />
                  </p>
                  <p className="text-xs text-muted">
                    {t("Owner", "المسؤول")}:{" "}
                    {a.owner || t("Not specified", "غير محدد")} ·{" "}
                    {t("Deadline", "الموعد")}:{" "}
                    {a[`due_${lang}`] || a.due || t("Not specified", "غير محدد")}
                  </p>
                  <Flags flags={flags} item="action" index={i} lang={lang} />
                  </div>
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
                            `${a[`description_${lang}`]} | ${a.owner || t("Not specified", "غير محدد")} | ${a[`due_${lang}`] || a.due || t("Not specified", "غير محدد")}`,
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
                  disabled={summary.approved || editing || !!busy}
                  onClick={() =>
                    run("approve", () => api.approveSummary(meeting.id, ""))
                  }
                >
                  {t("Approve summaries", "اعتماد الملخصات")}
                </Button>
                <Button
                  variant="secondary"
                  disabled={!summary.approved || !!busy}
                  onClick={() =>
                    run("audio", () => api.synthesiseSummary(meeting.id))
                  }
                >
                  {busy === "audio"
                    ? t(
                        "Generating audio… this takes a few minutes",
                        "جارٍ إنشاء الصوت… يستغرق بضع دقائق",
                      )
                    : t("Generate approved audio", "إنشاء الصوت المعتمد")}
                </Button>
              </>
            )}
          </div>
          {summary.approved && (
            <div className="mt-6 space-y-4 border-t border-line pt-5">
              {(summary.audio_en || summary.audio_ar) && (
                <div>
                  <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold">
                    <Icon name="play" width={14} height={14} className="text-accent" />
                    {t("Listen to the summary", "استمع إلى الملخص")}
                  </h3>
                  <div className="flex flex-col gap-2 md:flex-row">
                    {summary.audio_en && <AudioPlayer file={summary.audio_en} label="English summary" lang="en" />}
                    {summary.audio_ar && <AudioPlayer file={summary.audio_ar} label="الملخص بالعربية" lang="ar" />}
                  </div>
                </div>
              )}
              <div>
                <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold">
                  <Icon name="download" width={14} height={14} className="text-accent" />
                  {t("Export minutes", "تصدير المحضر")}
                </h3>
                <div className="flex flex-wrap gap-2">
                  {([
                    ["pdf", "en", "English PDF"],
                    ["pdf", "ar", "PDF عربي"],
                    ["docx", "en", "English Word"],
                    ["docx", "ar", "Word عربي"],
                  ] as const).map(([kind, l, label]) => (
                    <Button
                      key={`${kind}-${l}`}
                      variant="secondary"
                      onClick={() =>
                        run(kind, () =>
                          (kind === "pdf" ? openPdf : download)(
                            `/api/sessions/${meeting.id}/summary/${kind}?language=${l}`,
                            kind === "pdf" ? `summary-${l}.pdf` : `minutes-${l}.docx`,
                          ),
                        )
                      }
                    >
                      <Icon name="file" width={15} height={15} />
                      {label}
                    </Button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </>
      )}
      {!!meeting.highlights?.length && (
        <div className="mt-6 border-t border-line pt-5">
          <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold">
            <Icon name="flag" width={14} height={14} className="text-accent" />
            {t("Pinned during the meeting", "مثبّت أثناء الاجتماع")}
          </h3>
          <ul className="space-y-2">
            {meeting.highlights.map((h) => (
              <li key={h.id} className="flex gap-3 rounded-lg bg-canvas p-3 text-sm">
                <span className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold ${h.kind === "decision" ? "bg-accent-soft text-accent" : "border border-line text-muted"}`}>
                  {h.kind === "decision" ? t("Decision", "قرار") : t("Note", "ملاحظة")}
                </span>
                <p dir="auto" className="min-w-0 flex-1">
                  {h.text}
                  <Citations stamps={[h.timestamp]} jumpTo={jumpTo} />
                </p>
              </li>
            ))}
          </ul>
        </div>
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
