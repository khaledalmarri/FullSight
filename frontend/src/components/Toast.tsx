"use client";

/**
 * Short confirmations ("Saved", "Invite sent") that appear in a corner and
 * leave on their own. Errors stay longer and can be dismissed; everything is
 * announced to screen readers through one polite live region.
 */

import { createContext, useCallback, useContext, useRef, useState, type ReactNode } from "react";
import { Icon } from "./Icon";

type Tone = "success" | "error" | "info";
type Toast = { id: number; message: string; tone: Tone };
type Notify = (message: string, tone?: Tone) => void;

const Context = createContext<Notify>(() => undefined);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const next = useRef(0);
  const dismiss = useCallback((id: number) => setToasts((all) => all.filter((t) => t.id !== id)), []);
  const notify = useCallback<Notify>((message, tone = "success") => {
    const id = ++next.current;
    setToasts((all) => [...all.slice(-3), { id, message, tone }]);
    setTimeout(() => dismiss(id), tone === "error" ? 7000 : 3500);
  }, [dismiss]);
  return (
    <Context.Provider value={notify}>
      {children}
      <div aria-live="polite" className="toast-stack">
        {toasts.map((t) => (
          <div key={t.id} role={t.tone === "error" ? "alert" : "status"} className={`toast toast-${t.tone}`}>
            <Icon name={t.tone === "error" ? "alert" : t.tone === "info" ? "bell" : "check"} width={18} height={18} />
            <span className="min-w-0 flex-1">{t.message}</span>
            <button className="toast-close" aria-label="Dismiss" onClick={() => dismiss(t.id)}>
              <Icon name="close" width={14} height={14} />
            </button>
          </div>
        ))}
      </div>
    </Context.Provider>
  );
}

export const useToast = () => useContext(Context);
