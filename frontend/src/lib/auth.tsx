"use client";

/**
 * Who is signed in.
 *
 * Identity now comes from a password at login and is carried in a bearer token
 * the backend issued; it is no longer a string the user types. The token is
 * kept in localStorage so a reload or a navigation between routes stays signed
 * in, and every API call attaches it.
 */

import { useRouter } from "next/navigation";
import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
  type ReactNode,
} from "react";

import { api, applyAuthToken } from "./api";
import { useAsyncEffect } from "./useLoader";
import type { DirectoryUser } from "./types";

const TOKEN_KEY = "full_sight_token";

interface AuthContextValue {
  user: DirectoryUser | null;
  token: string | null;
  /** False until the stored token has been checked, so guards don't bounce a
   *  signed-in user to /login during the first paint. */
  ready: boolean;
  login: (account: string, password: string) => Promise<DirectoryUser>;
  logout: () => Promise<void>;
  refresh: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue>({
  user: null,
  token: null,
  ready: false,
  login: async () => {
    throw new Error("AuthProvider missing");
  },
  logout: async () => {},
  refresh: async () => {},
});

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<DirectoryUser | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const router = useRouter();

  // Restore a stored session, and confirm with the backend that the token is
  // still good — it may have been revoked while this tab was closed. All of it
  // runs inside the async flow so nothing sets state synchronously during the
  // effect, and a result that arrives after unmount is dropped.
  useAsyncEffect(
    async (isCurrent) => {
      const stored = (() => {
        try {
          return window.localStorage.getItem(TOKEN_KEY);
        } catch {
          return null; // private mode or blocked storage
        }
      })();

      if (stored) {
        applyAuthToken(stored);
        try {
          const me = await api.me();
          if (!isCurrent()) return;
          setToken(stored);
          setUser(me);
        } catch {
          if (!isCurrent()) return;
          applyAuthToken(null);
          try {
            window.localStorage.removeItem(TOKEN_KEY);
          } catch {
            /* ignore */
          }
        }
      }

      if (isCurrent()) setReady(true);
    },
    [],
  );

  const login = useCallback(async (account: string, password: string) => {
    const { token: issued, user: signedIn } = await api.login(account, password);
    applyAuthToken(issued);
    setToken(issued);
    setUser(signedIn);
    try {
      window.localStorage.setItem(TOKEN_KEY, issued);
    } catch {
      /* not remembering across reloads is better than failing the sign-in */
    }
    return signedIn;
  }, []);

  const logout = useCallback(async () => {
    await api.logout().catch(() => {
      // Revoking server-side is best effort; dropping the local token is what
      // actually signs this browser out.
    });
    applyAuthToken(null);
    setToken(null);
    setUser(null);
    try {
      window.localStorage.removeItem(TOKEN_KEY);
    } catch {
      /* ignore */
    }
    router.push("/login");
  }, [router]);

  const refresh = useCallback(async () => {
    try {
      setUser(await api.me());
    } catch {
      setUser(null);
    }
  }, []);

  const value = useMemo(
    () => ({ user, token, ready, login, logout, refresh }),
    [user, token, ready, login, logout, refresh],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  return useContext(AuthContext);
}
