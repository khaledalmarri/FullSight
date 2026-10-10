"use client";
import {
  createContext,
  useContext,
  useEffect,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import { arabic } from "./translations";
type LanguageContext = {
  language: string;
  setLanguage: (value: string) => void;
  t: (en: string, ar?: string) => string;
};
const Context = createContext<LanguageContext | null>(null);
const subscribe = (callback: () => void) => {
  window.addEventListener("fullsight-language", callback);
  window.addEventListener("storage", callback);
  return () => {
    window.removeEventListener("fullsight-language", callback);
    window.removeEventListener("storage", callback);
  };
};
export function LanguageProvider({ children }: { children: ReactNode }) {
  const language = useSyncExternalStore(
    subscribe,
    () => (localStorage.getItem("fullsight-language") === "ar" ? "ar" : "en"),
    () => "en",
  );
  const change = (value: string) => {
    localStorage.setItem("fullsight-language", value);
    window.dispatchEvent(new Event("fullsight-language"));
  };
  useEffect(() => {
    document.documentElement.lang = language;
    document.documentElement.dir = language === "ar" ? "rtl" : "ltr";
  }, [language]);
  return (
    <Context.Provider
      value={{
        language,
        setLanguage: change,
        t: (en, ar) => (language === "ar" ? (ar ?? arabic[en] ?? en) : en),
      }}
    >
      {children}
    </Context.Provider>
  );
}
export function useI18n() {
  const context = useContext(Context);
  if (!context) throw new Error("Missing LanguageProvider");
  return context;
}

export function Trans({ children }: { children: string }) {
  const { t } = useI18n();
  return <>{t(children.trim())}</>;
}
