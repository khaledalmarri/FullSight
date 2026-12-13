"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { useI18n } from "@/lib/i18n";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { LogoMark } from "@/components/Logo";
import { Button, inputClass } from "@/components/ui";

export default function LoginPage() {
  const router = useRouter();
  const { t, language, setLanguage } = useI18n();
  const { login, user, ready } = useAuth();
  const [account, setAccount] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [defaultAdmin, setDefaultAdmin] = useState<string | null>(null);

  // Already signed in? Go where this person belongs.
  useEffect(() => {
    if (ready && user) router.replace(user.is_admin ? "/admin" : "/dashboard");
  }, [ready, user, router]);

  // Shown only while the directory is still untouched, so a fresh install can
  // be signed into without digging through the README.
  useEffect(() => {
    api
      .health()
      .then((h) => setDefaultAdmin(h.default_admin_account))
      .catch(() => setDefaultAdmin(null));
  }, []);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const signedIn = await login(account.trim(), password);
      // Admins land on the page where they manage people and teams;
      // everyone else lands on their meetings.
      router.replace(signedIn.is_admin ? "/admin" : "/dashboard");
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  };

  return (
    <div className="grid min-h-screen bg-canvas lg:grid-cols-2">
      <aside className="hidden flex-col justify-between bg-[#123e35] p-14 text-white lg:flex">
        <div className="flex items-center gap-3"><LogoMark size={30} /><span dir="ltr" className="text-xl font-semibold">Full Sight.</span></div>
        <div className="max-w-lg"><p className="mb-6 text-xs font-semibold uppercase tracking-[.2em] text-emerald-200">{t("Clarity in every conversation", "وضوح في كل محادثة")}</p><h2 className="text-5xl font-semibold leading-tight tracking-tight">{t("Better meetings. Shared understanding.", "اجتماعات أفضل. فهم مشترك.")}</h2><p className="mt-6 text-base leading-8 text-emerald-50/80">{t("Bring documents, conversations, and decisions together in one bilingual workspace.", "اجمع المستندات والمحادثات والقرارات في مساحة عمل واحدة باللغتين.")}</p><div className="mt-10 grid grid-cols-3 gap-4 border-t border-white/20 pt-6 text-sm text-emerald-100"><span>{t("Prepare", "حضّر")}</span><span>{t("Collaborate", "تعاون")}</span><span>{t("Follow through", "تابع التنفيذ")}</span></div></div>
        <p className="text-xs text-emerald-100/70">العربية · English</p>
      </aside>
      <div className="flex items-center justify-center p-6 py-12"><div className="w-full max-w-sm">
        <div className="mb-6 flex flex-col items-center gap-2 text-center">
          <span className="flex h-12 w-12 items-center justify-center rounded-xl bg-accent text-accent-ink">
            <LogoMark size={26} />
          </span>
          <h1 className="text-3xl font-semibold tracking-tight">{t("Welcome back", "مرحباً بعودتك")}</h1>
          <p className="text-sm text-muted">
            {t(
              "Multilingual meeting assistant for Emirati Arabic and English",
              "مساعد اجتماعات متعدد اللغات للعربية الإماراتية والإنجليزية",
            )}
          </p>
        </div>

        <select
          aria-label="Language / اللغة"
          className={`${inputClass} mb-3`}
          value={language}
          onChange={(e) => setLanguage(e.target.value)}
        >
          <option value="en">English</option>
          <option value="ar">العربية</option>
        </select>
        <form
          onSubmit={submit}
          className="flex flex-col gap-3 rounded-xl border border-line bg-panel p-6"
        >
          <label className="flex flex-col gap-1">
            <span className="text-[0.72rem] font-medium text-muted">
              {t("Username")}
            </span>
            <input
              className={inputClass}
              value={account}
              onChange={(e) => setAccount(e.target.value)}
              placeholder="you@example.ae"
              autoComplete="username"
              autoFocus
              required
            />
          </label>

          <label className="flex flex-col gap-1">
            <span className="text-[0.72rem] font-medium text-muted">
              {t("Password")}
            </span>
            <input
              className={inputClass}
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete="current-password"
              required
            />
          </label>

          {error && (
            <p
              role="alert"
              className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800"
            >
              {error}
            </p>
          )}

          <Button type="submit" disabled={busy} className="mt-1 w-full py-2">
            {busy ? "Signing in…" : "Sign in"}
          </Button>
        </form>

        {defaultAdmin && (
          <p className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-900">
            {t("Initial administrator:", "المسؤول الأولي:")}{" "}
            <code>{defaultAdmin}</code> · <code>fullsight-admin</code>.{" "}
            {t(
              "Change the default password after signing in.",
              "غيّر كلمة المرور الافتراضية بعد الدخول.",
            )}
          </p>
        )}
      </div></div>
    </div>
  );
}
