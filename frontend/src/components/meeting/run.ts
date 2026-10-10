/** Runs one labelled action with shared busy/error handling, then refreshes. */
export type Run = (label: string, action: () => Promise<unknown>) => Promise<void>;

import { api } from "@/lib/api";

/** End the meeting, waiting out the moment capture takes to stop. */
export async function endMeeting(id: string): Promise<void> {
  for (let attempt = 0; ; attempt++) {
    try {
      await api.endMeeting(id);
      return;
    } catch (e) {
      if (attempt >= 4 || !(e as Error).message.includes("still stopping")) throw e;
      await new Promise((r) => setTimeout(r, 1500));
    }
  }
}
