"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { Health, MeetingDetail, Participant } from "@/lib/types";
import { Button, Panel, inputClass } from "@/components/ui";
import type { Run } from "./run";

export function Capture({
  meeting,
  participant,
  run,
  busy,
}: {
  meeting: MeetingDetail;
  participant: Participant;
  run: Run;
  busy: string;
}) {
  const { t } = useI18n();
  const [source, setSource] = useState("mic");
  const [path, setPath] = useState("");
  const [devices, setDevices] = useState<Health["audio_devices"]>([]);
  const [mic, setMic] = useState("");
  const [loop, setLoop] = useState("");
  useEffect(() => {
    api
      .health()
      .then((h) => setDevices(h.audio_devices))
      .catch(() => {});
  }, []);
  const ended = ["ended", "cancelled"].includes(meeting.state);
  return (
    <Panel title={t("Organizer capture controls", "تحكم المنظم في الالتقاط")}>
      <p className="mb-3 text-xs text-muted">
        {t(
          "Capture uses audio devices on the machine running Full Sight. Start with microphone + Teams on speakers; use routed audio if quality is insufficient. Raw audio is not stored.",
          "يستخدم الالتقاط أجهزة الصوت على جهاز Full Sight. ابدأ بالميكروفون وصوت Teams عبر السماعات، أو استخدم توجيه الصوت عند الحاجة. لا يتم حفظ التسجيل الخام.",
        )}
      </p>
      <div className="flex flex-wrap gap-2">
        <select
          aria-label={t("Capture source", "مصدر الصوت")}
          className={`${inputClass} max-w-60`}
          value={source}
          onChange={(e) => setSource(e.target.value)}
        >
          <option value="mic">{t("Microphone", "الميكروفون")}</option>
          <option value="mixed">
            {t("Microphone + Teams output", "الميكروفون + صوت Teams")}
          </option>
          <option value="loopback">
            {t("Routed Teams output", "صوت Teams الموجه")}
          </option>
          <option value="file">{t("Test recording", "تسجيل للاختبار")}</option>
        </select>
        {source === "file" ? (
          <input
            aria-label={t("Recording path", "مسار التسجيل")}
            className={inputClass}
            value={path}
            onChange={(e) => setPath(e.target.value)}
            placeholder="/path/to/test.wav"
          />
        ) : (
          <select
            aria-label={t("Microphone device", "جهاز الميكروفون")}
            className={`${inputClass} max-w-60`}
            value={mic}
            onChange={(e) => setMic(e.target.value)}
          >
            <option value="">{t("Default input", "الإدخال الافتراضي")}</option>
            {devices.map((d) => (
              <option key={d.index} value={d.index}>
                {d.name}
              </option>
            ))}
          </select>
        )}
        {source === "mixed" && (
          <select
            aria-label={t("Teams audio device", "جهاز صوت Teams")}
            className={`${inputClass} max-w-60`}
            value={loop}
            onChange={(e) => setLoop(e.target.value)}
          >
            <option value="">
              {t("Choose routed Teams audio", "اختر صوت Teams الموجه")}
            </option>
            {devices.map((d) => (
              <option key={d.index} value={d.index}>
                {d.name}
              </option>
            ))}
          </select>
        )}
        <Button
          disabled={
            ended ||
            meeting.state === "live" ||
            !!busy ||
            (source === "mixed" && !loop)
          }
          onClick={() =>
            run("capture", () =>
              api.startCapture(meeting.id, {
                participant_id: participant.id,
                source,
                path,
                device: mic ? Number(mic) : null,
                mic_device: mic ? Number(mic) : null,
                loopback_device: loop ? Number(loop) : null,
                realtime: true,
              }),
            )
          }
        >
          {meeting.state === "paused"
            ? t("Resume capture", "استئناف الالتقاط")
            : t("Start capture", "بدء الالتقاط")}
        </Button>
        <Button
          variant="secondary"
          disabled={meeting.state !== "live" || !!busy}
          onClick={() =>
            run("pause", () => api.stopCapture(meeting.id, participant.id))
          }
        >
          {t("Pause capture", "إيقاف الالتقاط مؤقتاً")}
        </Button>
        <Button
          variant="danger"
          disabled={ended || !!busy}
          onClick={() => run("end", () => api.endMeeting(meeting.id))}
        >
          {t("End meeting & draft summaries", "إنهاء الاجتماع وصياغة الملخصات")}
        </Button>
      </div>
    </Panel>
  );
}
