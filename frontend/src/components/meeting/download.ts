import { api } from "@/lib/api";

/** Save a protected backend file (it needs the bearer token, so no plain link). */
export async function download(path: string, filename: string) {
  const url = URL.createObjectURL(await api.blob(path));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Show a protected PDF in a new tab, straight from memory.
 *
 * Opening a saved download goes through file://, which some Macs refuse
 * (endpoint security or privacy settings) with ERR_ACCESS_DENIED. The tab is
 * opened before the fetch so the browser still treats it as the user's click
 * and does not block it as a pop-up; if it is blocked anyway, fall back to a
 * normal download.
 */
export async function openPdf(path: string, filename: string) {
  const tab = window.open("", "_blank");
  let blob: Blob;
  try {
    blob = await api.blob(path);
  } catch (e) {
    tab?.close();
    throw e;
  }
  const url = URL.createObjectURL(new Blob([blob], { type: "application/pdf" }));
  if (tab) {
    tab.location.href = url;
  } else {
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
  }
  // The tab needs the URL while its viewer loads; release it later.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
