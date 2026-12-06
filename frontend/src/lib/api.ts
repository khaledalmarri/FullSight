/**
 * Client for the Full Sight Python backend.
 *
 * The backend is a separate service (FastAPI, owning speech recognition, the
 * language model, retrieval and the database); this app talks to it over HTTP
 * and, for live captions, a WebSocket. The base URL is configurable so the
 * frontend can be pointed at a backend on another port without a rebuild.
 */

import type {
  Answer,
  DirectoryUser,
  Team,
  Health,
  MeetingDetail,
  MeetingRow,
  Participant,
  SearchResult,
  TrackedAction,
  TranscriptSegment,
  Highlight,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";

/** The bearer token for the signed-in session, set by the auth provider. */
let authToken: string | null = null;

export function applyAuthToken(token: string | null) {
  authToken = token;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    ...((init?.headers as Record<string, string>) ?? {}),
  };
  // FormData must set its own multipart boundary, so Content-Type is left off.
  if (!(init?.body instanceof FormData))
    headers["Content-Type"] = "application/json";
  if (authToken) headers.Authorization = `Bearer ${authToken}`;

  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });

  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }

  if (!res.ok) {
    const detail =
      (data as { detail?: string; message?: string })?.detail ??
      (data as { message?: string })?.message ??
      `HTTP ${res.status}`;
    throw new ApiError(detail, res.status);
  }
  return data as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/api/health"),

  // ---- authentication ----
  login: (account: string, password: string) =>
    request<{ token: string; user: DirectoryUser }>(
      "/api/auth/login",
      json({ account, password }),
    ),
  logout: () =>
    request<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),
  me: () => request<DirectoryUser>("/api/auth/me"),
  changePassword: (currentPassword: string, newPassword: string) =>
    request<{ ok: boolean }>(
      "/api/auth/password",
      json({ current_password: currentPassword, new_password: newPassword }),
    ),

  // ---- teams ----
  listTeams: () => request<Team[]>("/api/teams"),
  createTeam: (name: string, description: string, members: string[]) =>
    request<Team>("/api/teams", json({ name, description, members })),
  setTeamMembers: (teamId: string, members: string[]) =>
    request<Team>(`/api/teams/${teamId}/members`, {
      method: "PUT",
      body: JSON.stringify({ members }),
    }),
  deleteTeam: (teamId: string) =>
    request<{ deleted: string }>(`/api/teams/${teamId}`, { method: "DELETE" }),

  // ---- user directory ----
  listUsers: () => request<DirectoryUser[]>("/api/users"),
  listInvitees: () => request<DirectoryUser[]>("/api/users?invitable=true"),
  createUser: (
    account: string,
    name: string,
    password: string,
    isAdmin: boolean,
  ) =>
    request<DirectoryUser>(
      "/api/users",
      json({ account, name, password, is_admin: isAdmin }),
    ),
  deleteUser: (account: string) =>
    request<{ removed: string }>(`/api/users/${encodeURIComponent(account)}`, {
      method: "DELETE",
    }),
  setUserPassword: (account: string, password: string) =>
    request<{ ok: boolean }>(
      `/api/users/${encodeURIComponent(account)}/password`,
      json({ password }),
    ),

  // ---- meetings ----
  listMeetings: () => request<MeetingRow[]>("/api/sessions"),
  getMeeting: (id: string) => request<MeetingDetail>(`/api/sessions/${id}`),
  createMeeting: (body: {
    title: string;
    scheduled_start: number | null;
    scheduled_end: number | null;
    place: string | null;
    invitees: string[];
    team_id?: string | null;
    // A draft is visible only to its organizer until confirmMeeting.
    draft?: boolean;
  }) => request<MeetingDetail>("/api/sessions", json(body)),
  confirmMeeting: (id: string) =>
    request<MeetingDetail>(`/api/sessions/${id}/confirm`, json({})),
  cancelMeeting: (id: string) =>
    request<{ state: string }>(`/api/sessions/${id}/cancel`, json({})),
  editMeeting: (id: string, body: object) =>
    request<MeetingDetail>(`/api/sessions/${id}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),

  // The account comes from the token: you can only decline for yourself.
  decline: (id: string) =>
    request<{ declined_by: string[] }>(`/api/sessions/${id}/decline`, {
      method: "POST",
    }),
  undecline: (id: string) =>
    request<{ declined_by: string[] }>(`/api/sessions/${id}/undecline`, {
      method: "POST",
    }),

  join: (id: string, isHost = true) =>
    request<{ participant: Participant; session: MeetingDetail }>(
      `/api/sessions/${id}/join`,
      json({ is_host: isHost }),
    ),

  /** `role`: "main" is shown to everyone in the room (one file); "supporting"
   *  is read by the AI for questions. Omitted, the first document becomes main. */
  uploadDocuments: (id: string, files: FileList | File[], role?: "main" | "supporting") => {
    const form = new FormData();
    for (const f of Array.from(files)) form.append("files", f);
    const query = role ? `?role=${role}` : "";
    return request<{
      documents: MeetingDetail["documents"];
      indexed_passages: number;
    }>(`/api/sessions/${id}/documents${query}`, { method: "POST", body: form });
  },

  buildAgenda: (id: string, nItems = 5) =>
    request<{ agenda: MeetingDetail["agenda"]; count: number }>(
      `/api/sessions/${id}/agenda`,
      json({ n_items: nItems }),
    ),
  removeAgendaItem: (id: string, itemId: string) =>
    request<{ agenda: MeetingDetail["agenda"] }>(`/api/sessions/${id}/agenda/${itemId}`, {
      method: "DELETE",
    }),
  // The organizer describes the change; the model rewrites from the documents.
  rewriteAgenda: (id: string, instruction: string) =>
    request<{ agenda: MeetingDetail["agenda"]; count: number }>(
      `/api/sessions/${id}/agenda/rewrite`,
      json({ instruction }),
    ),

  startCapture: (
    id: string,
    body: {
      participant_id: string;
      source: string;
      path?: string;
      realtime?: boolean;
      device?: number | null;
      mic_device?: number | null;
      loopback_device?: number | null;
      asr_condition?: string;
    },
  ) =>
    request<{ state: string; source: string; asr_condition: string }>(
      `/api/sessions/${id}/start`,
      json(body),
    ),

  stopCapture: (id: string, participantId: string) =>
    request<{
      state: string;
      segments: number;
      latency: MeetingDetail["latency"];
    }>(`/api/sessions/${id}/stop`, json({ participant_id: participantId })),

  ask: (id: string, question: string, webSearch = false) =>
    request<Answer>(
      `/api/sessions/${id}/ask`,
      json({ question, web_search: webSearch }),
    ),
  history: (id: string) => request<Answer[]>(`/api/sessions/${id}/questions`),
  endMeeting: (id: string) =>
    request<unknown>(`/api/sessions/${id}/end`, json({})),
  approveAgenda: (id: string) =>
    request<unknown>(`/api/sessions/${id}/agenda/approve`, json({})),
  editAgenda: (id: string, itemId: string, body: object) =>
    request<unknown>(`/api/sessions/${id}/agenda/${itemId}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  reuseAgenda: (id: string, body: object) =>
    request<unknown>(`/api/sessions/${id}/agenda/reuse`, json(body)),
  editSummary: (id: string, body: object) =>
    request<unknown>(`/api/sessions/${id}/summary`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  correctTranscript: (id: string, segmentId: string, text: string) =>
    request<unknown>(`/api/sessions/${id}/transcript/${segmentId}`, {
      method: "PATCH",
      body: JSON.stringify({ text }),
    }),
  setMainDocument: (id: string, filename: string) =>
    request<unknown>(
      `/api/sessions/${id}/documents/${encodeURIComponent(filename)}/main`,
      { method: "PUT" },
    ),
  setDocumentRole: (id: string, filename: string, role: "main" | "supporting") =>
    request<unknown>(
      `/api/sessions/${id}/documents/${encodeURIComponent(filename)}/role`,
      { method: "PUT", body: JSON.stringify({ role }) },
    ),
  removeDocument: (id: string, filename: string) =>
    request<unknown>(
      `/api/sessions/${id}/documents/${encodeURIComponent(filename)}`,
      { method: "DELETE" },
    ),
  present: (id: string, filename: string, page: number) =>
    request<unknown>(`/api/sessions/${id}/presentation`, {
      method: "PUT",
      body: JSON.stringify({ filename, page }),
    }),
  preview: (id: string, filename: string) =>
    request<{
      mode: "pages" | "text";
      pages: number;
      warning?: string;
      label?: string;
      units?: { text: string; locator: string }[];
    }>(`/api/sessions/${id}/documents/${encodeURIComponent(filename)}/view`),

  transcript: (id: string, language: string) =>
    request<{ segments: TranscriptSegment[] }>(
      `/api/sessions/${id}/transcript?language=${encodeURIComponent(language)}`,
    ),

  diarize: (id: string) =>
    request<{ speakers_found: number; transcript: TranscriptSegment[] }>(
      `/api/sessions/${id}/diarize`,
      json({}),
    ),
  mapSpeaker: (id: string, label: string, account: string) =>
    request<unknown>(
      `/api/sessions/${id}/speakers`,
      json({ label, account, by: "host" }),
    ),

  buildSummary: (id: string) =>
    request<{ summary: MeetingDetail["summary"] }>(
      `/api/sessions/${id}/summary`,
      json({}),
    ),
  approveSummary: (id: string, participantId: string) =>
    request<{ summary: MeetingDetail["summary"] }>(
      `/api/sessions/${id}/summary/approve`,
      json({ participant_id: participantId }),
    ),
  synthesiseSummary: (id: string) =>
    request<{
      audio: Record<string, string>;
      summary: MeetingDetail["summary"];
    }>(`/api/sessions/${id}/summary/audio`, json({})),
  // ---- across meetings ----
  search: (q: string) =>
    request<{ query: string; results: SearchResult[] }>(`/api/search?q=${encodeURIComponent(q)}`),
  listActions: () => request<TrackedAction[]>("/api/actions"),
  setActionDone: (id: string, index: number, done: boolean) =>
    request<{ summary: MeetingDetail["summary"] }>(`/api/sessions/${id}/actions/${index}`, {
      method: "PATCH",
      body: JSON.stringify({ done }),
    }),

  // ---- live progress ----
  setAgendaCovered: (id: string, itemId: string, covered: boolean) =>
    request<{ agenda: MeetingDetail["agenda"] }>(`/api/sessions/${id}/agenda/${itemId}/covered`, {
      method: "PUT",
      body: JSON.stringify({ covered }),
    }),
  pin: (id: string, segmentId: string, kind: Highlight["kind"]) =>
    request<{ highlights: Highlight[] }>(`/api/sessions/${id}/highlights`, json({ segment_id: segmentId, kind })),
  unpin: (id: string, highlightId: string) =>
    request<{ highlights: Highlight[] }>(`/api/sessions/${id}/highlights/${highlightId}`, { method: "DELETE" }),

  blob: async (path: string) => {
    const res = await fetch(`${API_BASE}${path}`, {
      headers: authToken ? { Authorization: `Bearer ${authToken}` } : {},
      cache: "no-store",
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new ApiError(data.detail ?? `HTTP ${res.status}`, res.status);
    }
    return res.blob();
  },
  socketAuth: () => JSON.stringify({ type: "authenticate", token: authToken }),

  websocketUrl: (id: string, participantId: string) => {
    const base = API_BASE.replace(/^http/, "ws");
    return `${base}/ws/${id}?participant=${encodeURIComponent(participantId)}`;
  },
};
