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
