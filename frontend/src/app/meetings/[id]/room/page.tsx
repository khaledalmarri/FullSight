"use client";

/**
 * The meeting room: a full-screen presenter view.
 *
 * The shared document fills the screen and live captions run across its bottom
 * on a black band, like subtitles in presentation mode. Everything else — the
 * private Ask panel, the running transcript and the organizer's capture
 * controls — lives in a drawer so it never covers the slide unless asked for.
 */

import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useI18n } from "@/lib/i18n";
import type { Answer, MeetingDetail, Participant, TranscriptSegment } from "@/lib/types";
import { Capture } from "@/components/meeting/Capture";
import { Chat } from "@/components/meeting/Chat";
import { endMeeting, type Run } from "@/components/meeting/run";
import { speakerClass } from "@/components/meeting/speakers";

type Drawer = "ask" | "transcript" | "agenda" | "controls" | null;
const CAPTION_HOLD_MS = 6000;
type Preview = Awaited<ReturnType<typeof api.preview>>;
const docPath = (id: string, file: string) =>
  `/api/sessions/${id}/documents/${encodeURIComponent(file)}`;

export default function RoomPage() {
  return (
    <Suspense fallback={<div className="fixed inset-0 bg-black" />}>
      <Room />
    </Suspense>
  );
}

function Room() {
  const { id } = useParams<{ id: string }>();
  const query = useSearchParams();
  const router = useRouter();
  const { user } = useAuth();
  const { t, language } = useI18n();
  const [meeting, setMeeting] = useState<MeetingDetail | null>(null);
  const [participant, setParticipant] = useState<Participant | null>(null);
  const [segments, setSegments] = useState<TranscriptSegment[]>([]);
  const [partial, setPartial] = useState("");
  const [captionLang, setCaptionLang] = useState("original");
  const [captionsOn, setCaptionsOn] = useState(true);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");
  const [drawer, setDrawer] = useState<Drawer>(null);
  const [chrome, setChrome] = useState(true);
  const initialDoc = query.get("doc");
  const [following, setFollowing] = useState(!initialDoc);
  const [browse, setBrowse] = useState<{ filename: string; page: number } | null>(
    initialDoc ? { filename: initialDoc, page: Number(query.get("page") || 1) } : null,
  );
  const [speaking, setSpeaking] = useState(false);
  const socket = useRef<WebSocket | null>(null);
  const hideTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const captionTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  // The backend re-sends an unchanged partial on every tick while an utterance
  // stays open (steady background noise can hold it open), and re-sends old
  // segments when they are corrected or translated. Neither is new speech, so
  // neither may keep the captions on screen.
  const lastPartial = useRef("");
  const seenSegments = useRef(new Set<string>());

  // Subtitles clear after a few seconds of silence instead of lingering.
  const showCaptions = useCallback(() => {
    setSpeaking(true);
    clearTimeout(captionTimer.current);
    captionTimer.current = setTimeout(() => setSpeaking(false), CAPTION_HOLD_MS);
  }, []);
  useEffect(() => () => clearTimeout(captionTimer.current), []);

  const refresh = useCallback(async () => {
    setMeeting(await api.getMeeting(id));
  }, [id]);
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

  // Entering the room is joining the meeting.
  useEffect(() => {
    let alive = true;
    api
      .join(id)
      .then(async (out) => {
        if (!alive) return;
        setParticipant(out.participant);
        setMeeting(out.session);
        setSegments((await api.transcript(id, "original")).segments);
      })
      .catch(async (e) => {
        if (!alive) return;
        // A cancelled meeting can't be joined, but its details still load, so
        // the room shows a proper cancelled screen instead of the raw error.
        try {
          const detail = await api.getMeeting(id);
          if (!alive) return;
          setMeeting(detail);
          if (detail.state === "cancelled") return;
        } catch {
          // fall through to the join error
        }
        setError((e as Error).message);
      });
    return () => {
      alive = false;
    };
  }, [id]);

  useEffect(() => {
    const timer = setInterval(() => refresh().catch(() => undefined), 5000);
    return () => clearInterval(timer);
  }, [refresh]);

  useEffect(() => {
    if (!participant) return;
    let disposed = false;
    let retry: ReturnType<typeof setTimeout>;
    const connect = () => {
      const ws = new WebSocket(api.websocketUrl(id, participant.id));
      socket.current = ws;
      ws.onopen = () => {
        ws.send(api.socketAuth());
        setConnected(true);
      };
      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === "hello" || msg.type === "transcript" || msg.type === "speakers") {
          const all: TranscriptSegment[] = msg.transcript ?? msg.segments ?? [];
          all.forEach((s) => seenSegments.current.add(s.id));
          setSegments(all);
        } else if (msg.type === "segment") {
          setSegments((old) =>
            [...old.filter((s) => s.id !== msg.segment.id), msg.segment].sort((a, b) => a.start - b.start),
          );
          setPartial("");
          lastPartial.current = "";
          if (!seenSegments.current.has(msg.segment.id)) {
            seenSegments.current.add(msg.segment.id);
            showCaptions();
          }
        } else if (msg.type === "partial") {
          setPartial(msg.text);
          if (msg.text && msg.text !== lastPartial.current) showCaptions();
          lastPartial.current = msg.text;
        }
        else if (msg.type === "error") setError(msg.message);
        else {
          if (msg.type === "state") setPartial("");
          refresh().catch(() => undefined);
        }
      };
      ws.onclose = (event) => {
        setConnected(false);
        if (!disposed && event.code !== 4003) retry = setTimeout(connect, 2000);
      };
    };
    connect();
    const ping = setInterval(() => {
      if (socket.current?.readyState === WebSocket.OPEN)
        socket.current.send(JSON.stringify({ type: "ping" }));
    }, 25000);
    return () => {
      disposed = true;
      clearTimeout(retry);
      clearInterval(ping);
      socket.current?.close();
    };
  }, [id, participant, refresh, showCaptions]);

  // Controls fade out while the presentation is being watched.
  const wake = useCallback(() => {
    setChrome(true);
    clearTimeout(hideTimer.current);
    hideTimer.current = setTimeout(() => setChrome(false), 3500);
  }, []);
  useEffect(() => {
    hideTimer.current = setTimeout(() => setChrome(false), 3500);
    return () => clearTimeout(hideTimer.current);
  }, []);

  const host = !!meeting && meeting.organizer === user?.account;
  const shared = meeting?.presentation.filename ? meeting.presentation : null;
  const mainDoc = meeting?.documents.find((d) => d.role === "main")?.filename ?? null;
  const supportingDocs = meeting?.documents.filter((d) => d.role !== "main") ?? [];
  // Until the organizer presents something, everyone sees the main document.
  const fallback = mainDoc ? { filename: mainDoc, page: 1 } : null;
  const selected = following ? (shared ?? browse ?? fallback) : browse;

  // The organizer entering an unpresented meeting puts the main document on
  // everyone's screen, so participants are never left waiting on a blank room.
  const autoPresented = useRef(false);
  useEffect(() => {
    if (!host || !mainDoc || shared || autoPresented.current) return;
    if (!meeting || ["ended", "cancelled"].includes(meeting.state)) return;
    autoPresented.current = true;
    api.present(id, mainDoc, 1).then(refresh).catch(() => undefined);
  }, [host, mainDoc, shared, meeting, id, refresh]);

  const changePage = (filename: string, page: number) => {
    setBrowse({ filename, page });
    if (!host) setFollowing(false);
    else if (following) run("present", () => api.present(id, filename, page));
  };
  const selectedFile = selected?.filename ?? null;

  const chooseLanguage = (value: string) => {
    setCaptionLang(value);
    if (socket.current?.readyState === WebSocket.OPEN)
      socket.current.send(JSON.stringify({ type: "set_language", language: value }));
    else api.transcript(id, value).then((r) => setSegments(r.segments)).catch(() => undefined);
  };

  const citation = (e: Answer["evidence"][number]) => {
    if (e.kind === "transcript") {
      setDrawer("transcript");
      setTimeout(() =>
        document
          .getElementById(`room-segment-${segments.find((s) => s.start === e.start)?.id}`)
          ?.scrollIntoView({ behavior: "smooth", block: "center" }),
      );
    } else if (e.source) {
      setFollowing(false);
      setBrowse({ filename: e.source, page: e.page || 1 });
    }
  };

  const finish = async () => {
    if (!confirm(t(
      "End the meeting for everyone? Capture stops and draft summaries are generated.",
      "إنهاء الاجتماع للجميع؟ سيتوقف الالتقاط وتُنشأ مسودات الملخصات.",
    ))) return;
    setBusy("end");
    setError("");
    try {
      await endMeeting(id);
      if (document.fullscreenElement) await document.exitFullscreen().catch(() => undefined);
      router.push(`/meetings/${id}?tab=summary`);
    } catch (e) {
      setError((e as Error).message);
      setBusy("");
    }
  };

  const toggleFullscreen = () => {
    if (document.fullscreenElement) document.exitFullscreen().catch(() => undefined);
    else document.documentElement.requestFullscreen().catch(() => undefined);
  };

  const recent = segments.slice(-2);
  const text = (seg: TranscriptSegment) =>
    seg.text[captionLang as keyof typeof seg.text] || seg.text.original;

  return (
    <div
      className="fixed inset-0 z-50 flex flex-col overflow-hidden bg-black text-white"
      onMouseMove={wake}
      onKeyDown={wake}
    >
      {/* Top bar */}
      <header
        className={`absolute inset-x-0 top-0 z-20 flex flex-wrap items-center gap-2 bg-gradient-to-b from-black/90 to-transparent px-4 pb-6 pt-3 text-sm transition-opacity duration-300 ${chrome || drawer ? "opacity-100" : "pointer-events-none opacity-0"}`}
      >
        <Link
          href={`/meetings/${id}`}
          onClick={() => document.fullscreenElement && document.exitFullscreen().catch(() => undefined)}
          className="rounded-md bg-white/10 px-3 py-1.5 hover:bg-white/20"
        >
          {t("← Leave room", "مغادرة الغرفة ←")}
        </Link>
        <span className="truncate font-semibold" dir="auto">{meeting?.title ?? ""}</span>
        {meeting?.state === "live" && (
          <span className="flex items-center gap-1.5 rounded-full bg-red-600/90 px-2.5 py-0.5 text-xs font-semibold">
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-white" />
            {t("Live", "مباشر")}
          </span>
        )}
        {meeting?.state === "paused" && (
          <span className="rounded-full bg-white/15 px-2.5 py-0.5 text-xs">{t("Paused", "متوقف مؤقتاً")}</span>
        )}
        {!connected && participant && (
          <span className="text-xs text-white/60">{t("Reconnecting…", "جار إعادة الاتصال…")}</span>
        )}
        <div className="ms-auto flex flex-wrap items-center gap-2">
          <select
            aria-label={t("Document", "المستند")}
            className="room-select max-w-52"
            value={selected?.filename ?? ""}
            onChange={(e) => e.target.value && changePage(e.target.value, 1)}
          >
            <option value="">{t("Choose a document", "اختر مستنداً")}</option>
            {mainDoc && (
              <optgroup label={t("Main document", "المستند الرئيسي")}>
                <option value={mainDoc}>{mainDoc}</option>
              </optgroup>
            )}
            {supportingDocs.length > 0 && (
              <optgroup label={t("Supporting documents", "المستندات الداعمة")}>
                {supportingDocs.map((d) => (
                  <option key={d.filename} value={d.filename}>{d.filename}</option>
                ))}
              </optgroup>
            )}
          </select>
          {selectedFile && selectedFile !== mainDoc && (
            <span className="rounded-full bg-amber-400/90 px-2 py-0.5 text-xs font-semibold text-black">
              {t("Supporting", "داعم")}
            </span>
          )}
          <select
            aria-label={t("Caption language", "لغة التعليقات")}
            className="room-select"
            value={captionLang}
            onChange={(e) => chooseLanguage(e.target.value)}
          >
            <option value="original">{t("Captions: Original", "التعليقات: الأصلية")}</option>
            <option value="ar">{t("Captions: Arabic (MSA)", "التعليقات: العربية الفصحى")}</option>
            <option value="en">{t("Captions: English", "التعليقات: الإنجليزية")}</option>
          </select>
          <RoomButton active={captionsOn} onClick={() => setCaptionsOn(!captionsOn)}>
            {captionsOn ? t("CC on", "التعليقات ✓") : t("CC off", "التعليقات ✗")}
          </RoomButton>
          <RoomButton active={drawer === "ask"} onClick={() => setDrawer(drawer === "ask" ? null : "ask")}>
            {t("Ask", "اسأل")}
          </RoomButton>
          <RoomButton active={drawer === "transcript"} onClick={() => setDrawer(drawer === "transcript" ? null : "transcript")}>
            {t("Transcript", "النص")}
          </RoomButton>
          {!!meeting?.agenda.length && (
            <RoomButton active={drawer === "agenda"} onClick={() => setDrawer(drawer === "agenda" ? null : "agenda")}>
              {t("Agenda", "الجدول")}{" "}
              <span className="tabular-nums opacity-70">
                {meeting.agenda.filter((a) => a.covered).length}/{meeting.agenda.length}
              </span>
            </RoomButton>
          )}
          {host && (
            <RoomButton active={drawer === "controls"} onClick={() => setDrawer(drawer === "controls" ? null : "controls")}>
              {t("Capture", "الالتقاط")}
            </RoomButton>
          )}
          <RoomButton onClick={toggleFullscreen}>{t("Full screen", "ملء الشاشة")}</RoomButton>
          {host && meeting && !["ended", "cancelled"].includes(meeting.state) && (
            <button
              onClick={finish}
              disabled={!!busy}
              className="rounded-md bg-red-600 px-3 py-1.5 text-sm font-semibold hover:bg-red-500 disabled:opacity-50"
            >
              {t("End meeting", "إنهاء الاجتماع")}
            </button>
          )}
        </div>
      </header>

      {busy === "end" && (
        <div role="status" className="absolute inset-0 z-40 flex flex-col items-center justify-center gap-3 bg-black/80">
          <span className="h-10 w-10 animate-spin rounded-full border-2 border-white/30 border-t-white" />
          <p>{t("Ending the meeting and drafting summaries…", "جارٍ إنهاء الاجتماع وإعداد مسودات الملخصات…")}</p>
        </div>
      )}
      {meeting?.state === "ended" && (
        <div className="absolute left-1/2 top-16 z-30 -translate-x-1/2 rounded-md bg-white/15 px-4 py-2 text-sm">
          {t("This meeting has ended.", "انتهى هذا الاجتماع.")}{" "}
          <Link href={`/meetings/${id}?tab=summary`} className="underline">
            {t("View summary", "عرض الملخص")}
          </Link>
        </div>
      )}
      {error && (
        <div role="alert" className="absolute left-1/2 top-16 z-30 -translate-x-1/2 rounded-md bg-red-700/95 px-4 py-2 text-sm">
          {error.charAt(0).toUpperCase() + error.slice(1)}
          <button className="ms-3 underline" onClick={() => setError("")}>
            {t("Dismiss", "إغلاق")}
          </button>
        </div>
      )}

      {/* Stage */}
      <main className={`relative flex min-h-0 flex-1 items-center justify-center transition-[margin] ${drawer ? "md:me-[400px]" : ""}`}>
        {meeting?.state === "cancelled" ? (
          <div className="max-w-md text-center">
            <p className="text-2xl font-semibold">{t("This meeting was cancelled", "أُلغي هذا الاجتماع")}</p>
            <p className="mt-2 text-white/60">
              {t("The room is closed. Its agenda and documents are still on the meeting page.", "الغرفة مغلقة. جدول الأعمال والمستندات ما زالت متاحة في صفحة الاجتماع.")}
            </p>
            <Link href={`/meetings/${id}`} className="mt-5 inline-block rounded-md bg-white/15 px-4 py-2 text-sm font-semibold hover:bg-white/25">
              {t("Back to the meeting", "العودة إلى الاجتماع")}
            </Link>
          </div>
        ) : selected && selectedFile ? (
          <Slide
            key={selectedFile}
            id={id}
            filename={selectedFile}
            page={selected.page}
            onPage={(page) => changePage(selectedFile, page)}
            chrome={chrome}
          />
        ) : (
          <p className="text-white/60">
            {meeting?.documents.length
              ? host
                ? t("Choose a document to present.", "اختر مستنداً لعرضه.")
                : t("Waiting for the presenter…", "بانتظار مقدم العرض…")
              : t("This meeting has no documents.", "لا توجد مستندات لهذا الاجتماع.")}
          </p>
        )}

        {!host && !following && (
          <button
            onClick={() => setFollowing(true)}
            className="absolute end-4 top-20 z-10 rounded-full bg-indigo-600 px-4 py-2 text-sm font-semibold shadow-lg hover:bg-indigo-500"
          >
            {t("Return to presenter", "العودة إلى مقدم العرض")}
          </button>
        )}

        {captionsOn && speaking && (recent.length > 0 || partial) && (
          <div className="room-captions pointer-events-none absolute inset-x-0 bottom-6 z-10 flex justify-center px-4">
            <div className="max-w-5xl rounded-md bg-black/90 px-6 py-3 text-center shadow-2xl" aria-live="polite">
              {recent.map((seg) => (
                <p key={seg.id} dir="auto" className="text-xl leading-snug md:text-2xl">
                  {seg.speaker_display && (
                    <span className={`speaker-name ${speakerClass(seg.speaker) || "speaker-5"} me-2 text-sm font-semibold`}>{seg.speaker_display}:</span>
                  )}
                  {text(seg)}
                </p>
              ))}
              {partial && (
                <p dir="auto" className="text-xl leading-snug text-white/60 md:text-2xl">
                  {partial}
                </p>
              )}
            </div>
          </div>
        )}
      </main>

      {/* Drawer */}
      {drawer && (
        <aside className="absolute inset-y-0 end-0 z-30 flex w-full flex-col overflow-y-auto bg-canvas text-ink shadow-2xl md:w-[400px]">
          <div className="flex items-center justify-between border-b border-line px-4 py-3">
            <span className="font-semibold">
              {drawer === "ask"
                ? t("Ask Full Sight · Private", "اسأل Full Sight · خاص")
                : drawer === "transcript"
                  ? t("Transcript", "النص")
                  : drawer === "agenda"
                    ? t("Agenda & decisions", "جدول الأعمال والقرارات")
                    : t("Capture controls", "تحكم الالتقاط")}
            </span>
            <button className="text-sm text-muted hover:text-ink" onClick={() => setDrawer(null)}>
              {t("Close", "إغلاق")}
            </button>
          </div>
          <div className="p-3">
            {drawer === "ask" && <Chat id={id} citation={citation} className="" />}
            {drawer === "transcript" && (
              <div className="flex flex-col gap-2">
                {!segments.length && (
                  <p className="text-sm text-muted">{t("No committed speech yet.", "لا يوجد نص مسجل بعد.")}</p>
                )}
                {segments.map((seg) => {
                  const pin = meeting?.highlights?.find((h) => h.segment_id === seg.id);
                  return (
                    <div id={`room-segment-${seg.id}`} key={seg.id} className={`group speaker-bar ${speakerClass(seg.speaker)} rounded-md px-2 py-1.5 text-sm ${pin ? "bg-accent-soft" : ""}`}>
                      <div className="flex items-center gap-2 text-xs text-muted">
                        <span dir="ltr" className="tabular-nums">{seg.timestamp}</span>
                        <span className="speaker-name font-semibold">{seg.speaker_display}</span>
                        {host && (
                          <button
                            className={`ms-auto rounded px-1.5 py-0.5 hover:text-accent ${pin ? "text-accent" : "opacity-0 group-hover:opacity-100 focus:opacity-100"}`}
                            onClick={() => run("pin", () => (pin ? api.unpin(id, pin.id) : api.pin(id, seg.id, "decision")))}
                          >
                            {pin ? t("Pinned ✓", "مثبّت ✓") : t("Pin as decision", "تثبيت كقرار")}
                          </button>
                        )}
                      </div>
                      <p dir="auto">{text(seg)}</p>
                    </div>
                  );
                })}
                {partial && <p dir="auto" className="text-sm italic text-muted">{partial}</p>}
              </div>
            )}
            {drawer === "agenda" && meeting && (
              <div className="flex flex-col gap-4">
                <div>
                  <div className="mb-1.5 flex justify-between text-xs text-muted">
                    <span>{t("Progress", "التقدم")}</span>
                    <span className="tabular-nums">{meeting.agenda.filter((a) => a.covered).length} / {meeting.agenda.length}</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-line">
                    <div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${(100 * meeting.agenda.filter((a) => a.covered).length) / Math.max(1, meeting.agenda.length)}%` }} />
                  </div>
                </div>
                <ol className="flex flex-col gap-2">
                  {meeting.agenda.map((item, i) => (
                    <li key={item.id} className={`flex items-start gap-3 rounded-lg border p-3 text-sm ${item.covered ? "border-accent/30 bg-accent-soft/60" : "border-line bg-panel"}`}>
                      {host ? (
                        <input
                          type="checkbox"
                          checked={!!item.covered}
                          onChange={() => run("covered", () => api.setAgendaCovered(id, item.id, !item.covered))}
                          aria-label={t("Covered", "تمت مناقشته")}
                          className="mt-0.5 h-4 w-4 shrink-0 accent-[var(--color-accent)]"
                        />
                      ) : (
                        <span className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full text-[10px] ${item.covered ? "bg-accent text-accent-ink" : "border border-line text-muted"}`}>
                          {item.covered ? "✓" : i + 1}
                        </span>
                      )}
                      <span dir="auto" className={item.covered ? "text-muted line-through" : "font-medium"}>
                        {(language === "ar" ? item.title_ar : item.title_en) || item.title_en || item.title_ar}
                      </span>
                    </li>
                  ))}
                </ol>
                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">{t("Decisions so far", "القرارات حتى الآن")}</h3>
                  {!meeting.highlights?.length ? (
                    <p className="text-xs text-muted">
                      {host
                        ? t("Pin a line in the transcript to add it here.", "ثبّت سطراً من النص لإضافته هنا.")
                        : t("The organizer's pinned decisions appear here.", "تظهر هنا القرارات التي يثبتها المنظم.")}
                    </p>
                  ) : (
                    <ul className="flex flex-col gap-2">
                      {meeting.highlights.map((h) => (
                        <li key={h.id} className="rounded-lg border border-line bg-panel p-3 text-sm">
                          <span className="mb-1 flex gap-2 text-xs text-muted">
                            <span dir="ltr" className="tabular-nums">{h.timestamp}</span>
                            {h.speaker && <span className="font-semibold">{h.speaker}</span>}
                          </span>
                          <p dir="auto">{h.text}</p>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            )}
            {drawer === "controls" && meeting && participant && (
              <Capture meeting={meeting} participant={participant} run={run} busy={busy} />
            )}
          </div>
        </aside>
      )}
    </div>
  );
}

function RoomButton({
  children,
  onClick,
  active = false,
}: {
  children: React.ReactNode;
  onClick: () => void;
  active?: boolean;
}) {
  return (
    <button
      onClick={onClick}
      aria-pressed={active}
      className={`rounded-md px-3 py-1.5 text-sm ${active ? "bg-white text-black" : "bg-white/10 hover:bg-white/20"}`}
    >
      {children}
    </button>
  );
}

/** One page or slide, as large as the screen allows, with arrow-key paging. */
function Slide({
  id,
  filename,
  page,
  onPage,
  chrome,
}: {
  id: string;
  filename: string;
  page: number;
  onPage: (page: number) => void;
  chrome: boolean;
}) {
  const { t } = useI18n();
  const [info, setInfo] = useState<Preview | null>(null);
  const [image, setImage] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let alive = true;
    api
      .preview(id, filename)
      .then((v) => alive && setInfo(v))
      .catch((e) => alive && setError((e as Error).message));
    return () => {
      alive = false;
    };
  }, [id, filename]);

  useEffect(() => {
    if (info?.mode !== "pages") return;
    let alive = true;
    let url = "";
    api
      .blob(`${docPath(id, filename)}/pages/${page}`)
      .then((blob) => {
        url = URL.createObjectURL(blob);
        if (alive) setImage(url);
        else URL.revokeObjectURL(url);
      })
      .catch((e) => alive && setError((e as Error).message));
    return () => {
      alive = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [id, filename, page, info]);

  const pages = info?.pages ?? 1;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      if (["ArrowRight", "PageDown", " "].includes(e.key) && page < pages) {
        e.preventDefault();
        onPage(page + 1);
      } else if (["ArrowLeft", "PageUp"].includes(e.key) && page > 1) {
        e.preventDefault();
        onPage(page - 1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [page, pages, onPage]);

  return (
    <>
      <div className="flex h-full w-full items-center justify-center p-4 pt-16">
        {error ? (
          <p role="alert" className="text-red-300">{error}</p>
        ) : image ? (
          // A protected blob URL uses the participant's authenticated fetch.
          // eslint-disable-next-line @next/next/no-img-element
          <img src={image} alt={`${filename} · ${page}`} className="max-h-full max-w-full object-contain" />
        ) : info?.mode === "text" ? (
          <div dir="auto" className="max-h-full max-w-4xl overflow-y-auto whitespace-pre-wrap room-keep rounded-lg bg-white p-10 text-lg text-gray-900">
            {info.units?.[page - 1]?.text ?? t("No readable text", "لا يوجد نص مقروء")}
          </div>
        ) : (
          <p className="text-white/60">{t("Preparing page…", "جار تجهيز الصفحة…")}</p>
        )}
      </div>
      <div
        className={`absolute bottom-28 end-4 z-10 flex items-center gap-2 rounded-full bg-black/70 px-2 py-1 text-sm transition-opacity ${chrome ? "opacity-100" : "pointer-events-none opacity-0"}`}
      >
        <button
          aria-label={t("Previous page", "الصفحة السابقة")}
          disabled={page <= 1}
          onClick={() => onPage(page - 1)}
          className="rounded-full px-3 py-1 hover:bg-white/20 disabled:opacity-30"
        >
          ‹
        </button>
        <span dir="ltr">{page} / {info?.pages ?? "…"}</span>
        <button
          aria-label={t("Next page", "الصفحة التالية")}
          disabled={!info || page >= pages}
          onClick={() => onPage(page + 1)}
          className="rounded-full px-3 py-1 hover:bg-white/20 disabled:opacity-30"
        >
          ›
        </button>
      </div>
      {info?.warning && (
        <p className="absolute start-4 top-16 z-10 rounded bg-amber-500/90 px-3 py-1 text-xs text-black">{info.warning}</p>
      )}
    </>
  );
}
