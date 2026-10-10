"use client";

/**
 * "Rewrite with AI": the organizer says what they dislike about the agenda and
 * the model redrafts it from the meeting documents. Quick suggestions cover the
 * common requests; anything else can be typed in English or Arabic.
 */

import { useState } from "react";
import { useI18n } from "@/lib/i18n";
import { Button, inputClass } from "@/components/ui";

export function AgendaRewrite({
  onRewrite,
  disabled = false,
}: {
  onRewrite: (instruction: string) => Promise<void>;
  disabled?: boolean;
}) {
  const { t } = useI18n();
  const [instruction, setInstruction] = useState("");
  const [busy, setBusy] = useState(false);
  const suggestions = [
    t("Make it shorter", "اجعله أقصر"),
    t("Only 3 items", "3 بنود فقط"),
    t("Focus on decisions needed", "ركّز على القرارات المطلوبة"),
    t("Put the budget first", "ضع الميزانية أولاً"),
  ];
  const submit = async (text: string) => {
    if (!text.trim() || busy) return;
    setBusy(true);
    try {
      await onRewrite(text.trim());
      setInstruction("");
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="rounded-lg border border-indigo-200 bg-indigo-50/60 p-3">
      <p className="mb-2 flex items-center gap-2 text-sm font-semibold text-indigo-900">
        <span aria-hidden>✦</span>
        {t("Rewrite with AI", "إعادة الصياغة بالذكاء الاصطناعي")}
      </p>
      <div className="mb-2 flex flex-wrap gap-1.5">
        {suggestions.map((s) => (
          <button
            key={s}
            type="button"
            disabled={busy || disabled}
            onClick={() => submit(s)}
            className="rounded-full border border-indigo-200 bg-white px-3 py-1 text-xs text-indigo-900 hover:bg-indigo-100 disabled:opacity-50"
          >
            {s}
          </button>
        ))}
      </div>
      <div className="flex gap-2">
        <input
          dir="auto"
          className={`${inputClass} flex-1`}
          value={instruction}
          disabled={busy || disabled}
          onChange={(e) => setInstruction(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && submit(instruction)}
          placeholder={t(
            "Tell the AI what to change, e.g. “merge the schedule items”",
            "اطلب من الذكاء الاصطناعي ما تريد تغييره، مثل «ادمج بنود الجدول الزمني»",
          )}
          aria-label={t("How should the agenda change?", "كيف تريد تغيير جدول الأعمال؟")}
        />
        <Button onClick={() => submit(instruction)} disabled={busy || disabled || !instruction.trim()}>
          {busy ? t("Rewriting…", "جارٍ إعادة الصياغة…") : t("Rewrite", "أعد الصياغة")}
        </Button>
      </div>
    </div>
  );
}
