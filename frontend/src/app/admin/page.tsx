"use client";

/**
 * Admin: the accounts people sign in with, and the teams a meeting can be
 * scheduled for in one go.
 *
 * The route is admin-only on the server; this page refuses non-admins too so
 * they get an explanation rather than a wall of failed requests.
 */

import { useCallback, useState } from "react";

import {Trans, useI18n} from "@/lib/i18n";
import { api } from "@/lib/api";
import { useAsyncEffect } from "@/lib/useLoader";
import { useAuth } from "@/lib/auth";
import type { DirectoryUser, Team } from "@/lib/types";
import { Button, Field, Panel, inputClass } from "@/components/ui";

export default function AdminPage() {
  const { user, refresh } = useAuth();
  const { t } = useI18n();
  const [users, setUsers] = useState<DirectoryUser[] | null>(null);
  const [teams, setTeams] = useState<Team[] | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (isCurrent: () => boolean = () => true) => {
    try {
      const [u, t] = await Promise.all([api.listUsers(), api.listTeams()]);
      if (!isCurrent()) return;
      setUsers(u);
      setTeams(t);
      setError(null);
    } catch (err) {
      if (!isCurrent()) return;
      setError((err as Error).message);
    }
  }, []);

  useAsyncEffect(
    async (isCurrent) => {
      if (user?.is_admin) await load(isCurrent);
    },
    [user, load],
  );

  if (!user) return null;

  if (!user.is_admin) {
    return (
      <Panel title="Admin">
        <p className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          You&apos;re signed in as {user.account}. Managing accounts and teams is restricted to
          administrators.
        </p>
      </Panel>
    );
  }

  const flash = (message: string) => {
    setNotice(message);
    setTimeout(() => setNotice(null), 3500);
  };

  return (
    <>
      <div><p className="eyebrow mb-2">{t("Workspace settings", "إعدادات مساحة العمل")}</p><h1 className="page-heading">{t("Administration", "الإدارة")}</h1><p className="mt-3 text-sm text-muted">{t("Manage people, teams, and access in one place.", "أدر الأشخاص والفرق والوصول من مكان واحد.")}</p></div>
      {user.must_change_password && (
        <ChangePasswordPanel
          onChanged={() => {
            refresh();
            flash("Password changed.");
          }}
        />
      )}

      {notice && (
        <p className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2 text-sm text-emerald-800">
          {notice}
        </p>
      )}
      {error && (
        <p className="rounded-lg border border-red-200 bg-red-50 px-4 py-2 text-sm text-red-800">
          {error}
        </p>
      )}

      <UsersPanel
        users={users}
        currentAccount={user.account}
        onChanged={load}
        onFlash={flash}
        onError={setError}
      />
      <TeamsPanel
        teams={teams}
        users={(users ?? []).filter((u) => !u.is_admin)}
        onChanged={load}
        onFlash={flash}
        onError={setError}
      />
      {!user.must_change_password && (
        <ChangePasswordPanel onChanged={() => flash("Password changed.")} />
      )}
    </>
  );
}

function UsersPanel({
  users,
  currentAccount,
  onChanged,
  onFlash,
  onError,
}: {
  users: DirectoryUser[] | null;
  currentAccount: string;
  onChanged: () => void;
  onFlash: (m: string) => void;
  onError: (m: string) => void;
}) {
  const [account, setAccount] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [isAdmin, setIsAdmin] = useState(false);
  const [busy, setBusy] = useState(false);

  const create = async () => {
    setBusy(true);
    try {
      await api.createUser(account.trim(), name.trim(), password, isAdmin);
      setAccount("");
      setName("");
      setPassword("");
      setIsAdmin(false);
      onFlash("Account created.");
      onChanged();
    } catch (err) {
      onError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const remove = async (acct: string) => {
    if (!confirm(`Remove ${acct}? Their sign-in stops working immediately.`)) return;
    try {
      await api.deleteUser(acct);
      onFlash(`Removed ${acct}.`);
      onChanged();
    } catch (err) {
      onError((err as Error).message);
    }
  };

  const adminCount = (users ?? []).filter((u) => u.is_admin).length;

  return (
    <Panel title="Accounts">
      <p className="mb-3 text-sm text-muted">
        <Trans>Manage the people who can access your workspace.</Trans>
      </p>

      <div className="max-w-full overflow-x-auto" tabIndex={0} role="region" aria-label="Accounts"><table className="w-full border-collapse text-sm">
        <thead>
          <tr className="text-start text-[0.72rem] uppercase tracking-wide text-muted">
            <th className="border-b border-line py-2 pe-3"><Trans>Account</Trans></th>
            <th className="border-b border-line py-2 pe-3"><Trans>Name</Trans></th>
            <th className="border-b border-line py-2 pe-3"><Trans>Role</Trans></th>
            <th className="border-b border-line py-2" />
          </tr>
        </thead>
        <tbody>
          {users === null && (
            <tr>
              <td colSpan={4} className="py-3 text-muted">
                Loading…
              </td>
            </tr>
          )}
          {users?.map((u) => {
            const isLastAdmin = u.is_admin && adminCount <= 1;
            return (
              <tr key={u.id}>
                <td className="border-b border-line py-2 pe-3">
                  {u.account}
                  {u.account === currentAccount && (
                    <span className="ml-1 text-muted"><Trans>(you)</Trans></span>
                  )}
                </td>
                <td className="border-b border-line py-2 pe-3">{u.name}</td>
                <td
                  className={`border-b border-line py-2 pe-3 ${
                    u.is_admin ? "font-semibold text-accent" : ""
                  }`}
                >
                  {u.is_admin ? "Admin" : "Member"}
                </td>
                <td className="border-b border-line py-2 text-end">
                  <Button
                    variant="secondary"
                    className="px-2 py-1 text-xs"
                    disabled={isLastAdmin}
                    title={isLastAdmin ? "Can't remove the last remaining admin" : undefined}
                    onClick={() => remove(u.account)}
                  >
                    Remove
                  </Button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table></div>

      <div className="mt-4 grid items-end gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <Field label="Account">
          <input
            className={inputClass}
            value={account}
            onChange={(e) => setAccount(e.target.value)}
            placeholder="person@example.ae"
          />
        </Field>
        <Field label="Name">
          <input
            className={inputClass}
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="Full name"
          />
        </Field>
        <Field label="Password">
          <input
            className={inputClass}
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Set an initial password"
          />
        </Field>
        <label className="mb-2 flex shrink-0 items-center gap-1.5 text-sm">
          <input type="checkbox" checked={isAdmin} onChange={(e) => setIsAdmin(e.target.checked)} />
          Make admin
        </label>
        <Button className="mb-1" onClick={create} disabled={busy || !account.trim()}>
          {busy ? "Creating…" : "Create account"}
        </Button>
      </div>
    </Panel>
  );
}

function TeamsPanel({
  teams,
  users,
  onChanged,
  onFlash,
  onError,
}: {
  teams: Team[] | null;
  users: DirectoryUser[];
  onChanged: () => void;
  onFlash: (m: string) => void;
  onError: (m: string) => void;
}) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [members, setMembers] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);

  const toggle = (account: string) =>
    setMembers((prev) => {
      const next = new Set(prev);
      if (next.has(account)) next.delete(account);
      else next.add(account);
      return next;
    });

  const create = async () => {
    setBusy(true);
    try {
      await api.createTeam(name.trim(), description.trim(), [...members]);
      setName("");
      setDescription("");
      setMembers(new Set());
      onFlash("Team created.");
      onChanged();
    } catch (err) {
      onError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const remove = async (team: Team) => {
    if (!confirm(`Delete the team “${team.name}”? Meetings already scheduled keep their invitees.`))
      return;
    try {
      await api.deleteTeam(team.id);
      onFlash(`Deleted ${team.name}.`);
      onChanged();
    } catch (err) {
      onError((err as Error).message);
    }
  };

  return (
    <Panel title="Teams">
      <p className="mb-3 text-sm text-muted">
        A team is a named group of accounts. Scheduling a meeting for a team invites every member
        at once — that is what makes a session for the whole team one click instead of eight.
      </p>

      <div className="flex flex-col gap-2">
        {teams === null && <p className="text-sm text-muted"><Trans>Loading…</Trans></p>}
        {teams?.length === 0 && (
          <p className="text-sm text-muted"><Trans>No teams yet. Create one below.</Trans></p>
        )}
        {teams?.map((t) => (
          <div
            key={t.id}
            className="flex flex-wrap items-center gap-2 rounded-lg border border-line bg-canvas px-3 py-2.5"
          >
            <span className="font-medium">{t.name}</span>
            {t.description && (
              <span className="text-xs text-muted">{t.description}</span>
            )}
            <span className="text-xs text-muted">
              {t.members.length} member{t.members.length === 1 ? "" : "s"}
              {t.members.length > 0 && ` · ${t.member_accounts.join(", ")}`}
            </span>
            <Button
              variant="secondary"
              className="ml-auto px-2 py-1 text-xs"
              onClick={() => remove(t)}
            >
              Delete
            </Button>
          </div>
        ))}
      </div>

      <div className="mt-4 flex flex-col gap-3">
        <div className="flex flex-wrap items-end gap-3">
          <Field label="Team name">
            <input
              className={inputClass}
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Policy Unit"
            />
          </Field>
          <Field label="Description">
            <input
              className={inputClass}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="What this team meets about"
            />
          </Field>
        </div>

        <Field group label="Members">
          <div className="flex max-h-36 flex-col gap-1.5 overflow-y-auto rounded-md border border-line bg-canvas p-2">
            {users.length === 0 && (
              <span className="text-xs text-muted"><Trans>Create some accounts first.</Trans></span>
            )}
            {users.map((u) => (
              <label key={u.id} className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={members.has(u.account)}
                  onChange={() => toggle(u.account)}
                />
                <span className="font-medium">{u.name}</span>
                <span className="text-xs text-muted">{u.account}</span>
              </label>
            ))}
          </div>
        </Field>

        <Button className="self-start" onClick={create} disabled={busy || !name.trim()}>
          {busy ? "Creating…" : "Create team"}
        </Button>
      </div>
    </Panel>
  );
}

function ChangePasswordPanel({ onChanged }: { onChanged: () => void }) {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.changePassword(current, next);
      setCurrent("");
      setNext("");
      onChanged();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Panel title="Your password">
      <div className="flex flex-wrap items-end gap-3">
        <Field label="Current password">
          <input
            className={inputClass}
            type="password"
            value={current}
            onChange={(e) => setCurrent(e.target.value)}
            autoComplete="current-password"
          />
        </Field>
        <Field label="New password">
          <input
            className={inputClass}
            type="password"
            value={next}
            onChange={(e) => setNext(e.target.value)}
            placeholder="Choose a new password"
            autoComplete="new-password"
          />
        </Field>
        <Button className="mb-1" onClick={submit} disabled={busy || !current || !next}>
          {busy ? "Changing…" : "Change password"}
        </Button>
      </div>
      {error && <p className="mt-2 text-sm text-warn">{error}</p>}
    </Panel>
  );
}
