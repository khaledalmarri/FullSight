/**
 * A stable colour per speaker label, so the same person keeps one colour in
 * the transcript, the room captions and the pinned moments. Six slots cycle;
 * the hash keeps a label's slot independent of who spoke first.
 */
export function speakerClass(label: string | null | undefined): string {
  if (!label) return "";
  let h = 0;
  for (const ch of label) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return `speaker-${h % 6}`;
}
