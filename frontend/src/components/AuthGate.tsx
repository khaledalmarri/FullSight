"use client";

/**
 * Keeps signed-out people out of the app, and keeps the login page free of the
 * app shell.
 *
 * This is a convenience boundary, not the security boundary: every API route
 * checks the bearer token itself, so a user who bypassed this would still get
 * 401s. What it buys is that nobody sees an empty, broken-looking dashboard
 * before being told to sign in.
 */

import { usePathname, useRouter } from "next/navigation";
import { useEffect, type ReactNode } from "react";

import { useAuth } from "@/lib/auth";
import { LogoMark } from "./Logo";

const PUBLIC_ROUTES = ["/login"];

export function AuthGate({ children }: { children: ReactNode }) {
  const { user, ready } = useAuth();
  const pathname = usePathname();
  const router = useRouter();
  const isPublic = PUBLIC_ROUTES.includes(pathname);

  useEffect(() => {
    if (ready && !user && !isPublic) router.replace("/login");
  }, [ready, user, isPublic, router]);

  if (isPublic) return <>{children}</>;

  if (!ready) {
    return (
      <div role="status" className="flex min-h-screen flex-col items-center justify-center gap-4 text-sm text-muted">
        <span className="brand-mark animate-pulse"><LogoMark size={25} /></span>
        Loading…
      </div>
    );
  }

  if (!user) {
    // The redirect above is in flight; rendering the app here would flash
    // signed-in chrome at someone who is not signed in.
    return (
      <div role="status" className="flex min-h-screen flex-col items-center justify-center gap-4 text-sm text-muted">
        <span className="brand-mark animate-pulse"><LogoMark size={25} /></span>
        Redirecting to sign in…
      </div>
    );
  }

  return <>{children}</>;
}
