/** Shapes returned by the Full Sight FastAPI backend. */

export type MeetingStatus =
  | "scheduled"
  | "ready"
  | "live"
  | "paused"
  | "ended"
  | "cancelled";
export type CaptionLanguage = "original" | "ar" | "en";
export type ContentLanguage = "en" | "ar";

/** The calendar-sized summary from GET /api/sessions. */
export interface MeetingRow {
  id: string;
  team_id?: string | null;
  title: string;
  state: string;
  status: MeetingStatus;
  created_at: number;
  scheduled_start: number | null;
  scheduled_end: number | null;
  organizer: string | null;
  place: string | null;
  invitees: string[];
  declined_by: string[];
  confirmed: boolean;
  participants: number;
  segments: number;
  has_summary: boolean;
}

export interface AgendaItem {
  id: string;
  title_ar: string;
  title_en: string;
  detail_ar: string;
  detail_en: string;
  citations: string[];
  edited: boolean;
  covered?: boolean;
}

export interface ActionItem {
  description_ar: string;
  description_en: string;
  owner: string | null;
  due: string | null;
  due_en?: string | null;
  due_ar?: string | null;
  citations: string[];
  done?: boolean;
}

export interface SummaryFlag {
  item: "decision" | "action";
  index: number;
  language: "en" | "ar" | "both";
  code:
    | "number_not_in_transcript"
    | "number_not_at_citation"
    | "language_mismatch"
    | "citation_not_found";
  values: string[];
  detail: string;
}

export interface MeetingSummary {
  overview_ar?: string;
  overview_en?: string;
  topics_ar: string[];
  topics_en: string[];
  topic_details_ar?: string[];
  topic_details_en?: string[];
  decisions_ar: string[];
  decisions_en: string[];
  decision_citations?: string[][];
  flags?: SummaryFlag[];
  actions: ActionItem[];
  approved: boolean;
  audio_ar: string | null;
  audio_en: string | null;
}

export interface DocumentInfo {
  role?: "main" | "supporting";
  filename: string;
  pages: number;
  units: number;
  chars: number;
  ocr_pages: number[];
  error: string | null;
}

/** The full record from GET /api/sessions/{id}. */
export interface MeetingDetail extends MeetingRow {
  asr_condition: string;
  documents: DocumentInfo[];
  agenda: AgendaItem[];
  agenda_status: "draft" | "approved" | "needs_review";
  presentation: { filename: string | null; page: number };
  highlights?: Highlight[];
  participants_list?: Participant[];
  summary: MeetingSummary | null;
  speakers: {
    mapping: Record<string, string>;
    basis: Record<string, string>;
    note: string;
  };
  latency: {
    n?: number;
    mean_s?: number;
    median_s?: number;
    p90_s?: number;
    max_s?: number;
  };
  indexed_passages: number;
}

export interface Participant {
  id: string;
  account: string;
  is_host: boolean;
  caption_language: CaptionLanguage;
}

export interface DirectoryUser {
  id: string;
  account: string;
  name: string;
  is_admin: boolean;
  created_at: number;
  must_change_password: boolean;
}

export interface TeamMember {
  id: string;
  account: string;
  name: string;
  is_admin: boolean;
}

export interface Team {
  id: string;
  name: string;
  description: string | null;
  created_at: number;
  created_by: string | null;
  members: TeamMember[];
  member_accounts: string[];
}

export interface Health {
  status: string;
  asr_backend: string;
  asr_condition: string;
  asr_model?: string;
  llm_backend: string;
  llm_model: string;
  ocr_available: boolean;
  supported_uploads: string[];
  audio_devices: { index: number; name: string; channels: number }[];
  default_admin_account: string | null;
  device?: string;
  asr_language?: string;
  tts_backend?: string;
  embedding_model?: string;
}

/** A transcript line the organizer pinned during the meeting. */
export interface Highlight {
  id: string;
  segment_id: string;
  kind: "decision" | "note";
  text: string;
  timestamp: string;
  start: number;
  speaker: string;
  by: string;
}

export interface SearchResult {
  meeting_id: string;
  meeting_title: string;
  meeting_start: number;
  kind: "transcript" | "document" | "decision" | "action" | "topic" | "agenda";
  text: string;
  locator: string;
  start: number | null;
  page: number | null;
  source: string | null;
  score: number;
}

export interface TrackedAction {
  meeting_id: string;
  meeting_title: string;
  meeting_start: number;
  organizer: string | null;
  index: number;
  description_en: string;
  description_ar: string;
  owner: string | null;
  due: string | null;
  done: boolean;
  citations: string[];
}

/** One committed caption, carrying every rendering so the client picks locally. */
export interface TranscriptSegment {
  id: string;
  start: number;
  end: number;
  timestamp: string;
  speaker: string | null;
  speaker_display: string;
  language: string;
  asr_condition: string;
  text: { original: string; ar: string; en: string };
}

export interface Answer {
  question: string;
  available: boolean;
  answer?: string;
  text?: string;
  citations: string[];
  language: string;
  evidence: {
    id: string;
    citation: string;
    score: number;
    excerpt: string;
    source?: string;
    locator?: string;
    kind?: string;
    start?: number;
    page?: number;
  }[];
}
