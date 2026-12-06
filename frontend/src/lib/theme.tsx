"use client";

/**
 * Light, dark, or follow the system. The choice is stored per browser and
 * applied as a class on <html>, so the colour tokens in globals.css switch in
 * one place. An inline script in the layout applies it before first paint,
 * which avoids a white flash when a dark-mode user reloads.
 */

import { createContext, useContext, useEffect, useSyncExternalStore, type ReactNode } from "react";

export type ThemeChoice = "system" | "light" | "dark";
const KEY = "fullsight-theme";

export const THEME_SCRIPT = `(function(){try{var c=localStorage.getItem("${KEY}")||"system";var d=c==="dark"||(c==="system"&&matchMedia("(prefers-color-scheme: dark)").matches);document.documentElement.classList.toggle("dark",d);}catch(e){}})();`;

const subscribe = (cb: () => void) => {
  const media = matchMedia("(prefers-color-scheme: dark)");
  window.addEventListener("fullsight-theme", cb);
  window.addEventListener("storage", cb);
  media.addEventListener("change", cb);
  return () => {
    window.removeEventListener("fullsight-theme", cb);
    window.removeEventListener("storage", cb);
    media.removeEventListener("change", cb);
  };
};

const read = (): ThemeChoice => {
  const v = localStorage.getItem(KEY);
  return v === "light" || v === "dark" ? v : "system";
};

const Context = createContext<{ choice: ThemeChoice; dark: boolean; setChoice: (c: ThemeChoice) => void }>({
  choice: "system",
  dark: false,
  setChoice: () => undefined,
});

export function ThemeProvider({ children }: { children: ReactNode }) {
  const choice = useSyncExternalStore(subscribe, read, () => "system" as ThemeChoice);
  const systemDark = useSyncExternalStore(
    subscribe,
    () => matchMedia("(prefers-color-scheme: dark)").matches,
    () => false,
  );
  const dark = choice === "dark" || (choice === "system" && systemDark);
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);
  const setChoice = (c: ThemeChoice) => {
    localStorage.setItem(KEY, c);
    window.dispatchEvent(new Event("fullsight-theme"));
  };
  return <Context.Provider value={{ choice, dark, setChoice }}>{children}</Context.Provider>;
}

export const useTheme = () => useContext(Context);
