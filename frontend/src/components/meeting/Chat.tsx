"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { useAsyncEffect } from "@/lib/useLoader";
import type { Answer } from "@/lib/types";
import { Button, Panel, inputClass } from "@/components/ui";

export function Chat({
  id,
  citation,
  className = "xl:sticky xl:top-4",
}: {
  id: string;
  citation: (e: Answer["evidence"][number]) => void;
  className?: string;
}) {
  const { t } = useI18n();
  const [history, setHistory] = useState<Answer[]>([]);
  const [question, setQuestion] = useState("");
  const [web, setWeb] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useAsyncEffect(async () => {
    setHistory(await api.history(id));
  }, [id]);
  const ask = async () => {
    if (!question.trim() || busy) return;
    setBusy(true);
    setError("");
    try {
      const answer = await api.ask(id, question, web);
      setHistory((old) => [...old, answer]);
      setQuestion("");
      setWeb(false);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Panel
      className={className}
      title={t("Ask Full Sight · Private", "اسأل Full Sight · خاص")}
    >
      <p className="mb-3 text-xs text-muted">
        {t(
          "Only you can access these questions and answers, including after the meeting.",
          "أنت وحدك تستطيع الوصول إلى هذه الأسئلة والإجابات، حتى بعد الاجتماع.",
        )}
      </p>
      <div className="mb-3 max-h-[560px] space-y-3 overflow-y-auto">
        {history.map((a, i) => (
          <div
            key={i}
            className="rounded-lg border border-line bg-canvas p-3 text-sm"
          >
            <p dir="auto" className="mb-2 font-semibold">
              {a.question}
            </p>
            <p dir="auto">{a.answer ?? a.text}</p>
            {!a.available && (
              <p className="mt-1 text-xs text-warn">
                {t(
                  "Not supported by meeting sources",
                  "غير مدعوم بمصادر الاجتماع",
                )}
              </p>
            )}
            <div className="mt-2 flex flex-col gap-1">
              {a.evidence
                .filter((e) => a.citations.includes(e.citation))
                .map((e) => (
                  <button
                    key={e.id}
                    className="text-start text-xs text-accent underline"
                    onClick={() => citation(e)}
                  >
                    {e.citation}
                  </button>
                ))}
            </div>
          </div>
        ))}
      </div>
      <textarea
        aria-label={t("Your private question", "سؤالك الخاص")}
        dir="auto"
        className={inputClass}
        rows={3}
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        placeholder={t(
          "Ask about documents or completed speech…",
          "اسأل عن المستندات أو الكلام المسجل…",
        )}
      />
      <label className="my-2 flex items-center gap-2 text-xs">
        <input
          type="checkbox"
          checked={web}
          onChange={(e) => setWeb(e.target.checked)}
        />
        {t(
          "Web search (requires deployment configuration)",
          "بحث الويب (يتطلب إعداد الخدمة)",
        )}
      </label>
      {error && (
        <p role="alert" className="mb-2 text-xs text-warn">
          {error}
        </p>
      )}
      <Button
        className="w-full"
        disabled={busy || !question.trim()}
        onClick={ask}
      >
        {busy
          ? t("Asking…", "جار السؤال…")
          : t("Ask privately", "اسأل بشكل خاص")}
      </Button>
    </Panel>
  );
}
