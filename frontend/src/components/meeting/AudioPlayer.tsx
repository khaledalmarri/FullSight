"use client";

/**
 * Plays an approved summary read aloud by the voice model. The file is
 * fetched with the bearer token and played from a blob URL, so the protected
 * route never needs a token in the address.
 */

import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { Icon } from "@/components/Icon";
import { Spinner } from "@/components/ui";
import { download } from "./download";

const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

export function AudioPlayer({ file, label, lang }: { file: string; label: string; lang: "ar" | "en" }) {
  const { t } = useI18n();
  const audio = useRef<HTMLAudioElement>(null);
  const [src, setSrc] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [rate, setRate] = useState(1);
  const path = `/api/audio/${encodeURIComponent(file)}`;

  useEffect(() => () => {
    if (src) URL.revokeObjectURL(src);
  }, [src]);

  const toggle = async () => {
    const el = audio.current;
    if (!el) return;
    if (!src) {
      setLoading(true);
      setError("");
      try {
        const url = URL.createObjectURL(await api.blob(path));
        setSrc(url);
        el.src = url;
        el.playbackRate = rate;
        await el.play();
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setLoading(false);
      }
      return;
    }
    if (el.paused) await el.play().catch(() => undefined);
    else el.pause();
  };

  return (
    <div className="flex min-w-0 flex-1 items-center gap-3 rounded-xl border border-line bg-canvas p-3" dir={lang === "ar" ? "rtl" : "ltr"}>
      <audio
        ref={audio}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
      />
      <button
        onClick={toggle}
        aria-label={playing ? t("Pause", "إيقاف مؤقت") : t("Play", "تشغيل")}
        className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-accent text-accent-ink hover:brightness-110"
      >
        {loading ? <Spinner /> : <Icon name={playing ? "pause" : "play"} width={16} height={16} fill="currentColor" />}
      </button>
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm font-semibold">{label}</p>
        {error ? (
          <p className="text-xs text-red-700">{error}</p>
        ) : (
          <div className="mt-1 flex items-center gap-2" dir="ltr">
            <input
              type="range"
              min={0}
              max={duration || 0}
              step={0.1}
              value={time}
              disabled={!src}
              onChange={(e) => {
                if (audio.current) audio.current.currentTime = Number(e.target.value);
              }}
              aria-label={t("Position", "الموضع")}
              className="audio-range h-1 min-w-0 flex-1"
            />
            <span className="shrink-0 text-[11px] tabular-nums text-muted">
              {fmt(time)}{duration ? ` / ${fmt(duration)}` : ""}
            </span>
          </div>
        )}
      </div>
      <button
        onClick={() => {
          const next = rate === 1 ? 1.25 : rate === 1.25 ? 1.5 : 1;
          setRate(next);
          if (audio.current) audio.current.playbackRate = next;
        }}
        className="shrink-0 rounded-md border border-line px-1.5 py-0.5 text-[11px] font-semibold tabular-nums text-muted hover:text-ink"
        aria-label={t("Playback speed", "سرعة التشغيل")}
      >
        {rate}×
      </button>
      <button
        onClick={() => download(path, `summary-${lang}.mp3`).catch((e) => setError((e as Error).message))}
        className="icon-button shrink-0"
        aria-label={t("Download MP3", "تنزيل MP3")}
        title={t("Download MP3", "تنزيل MP3")}
      >
        <Icon name="download" width={18} height={18} />
      </button>
    </div>
  );
}
