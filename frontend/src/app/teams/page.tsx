"use client";
import { useState } from "react";
import { api, request } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useI18n } from "@/lib/i18n";
import { useAsyncEffect } from "@/lib/useLoader";
import type { DirectoryUser, Team } from "@/lib/types";
import { Button, Panel, Field, inputClass } from "@/components/ui";
export default function TeamsPage() {
  const { user } = useAuth();
  const { t } = useI18n();
  const [teams, setTeams] = useState<Team[]>([]);
  const [users, setUsers] = useState<DirectoryUser[]>([]);
  const [name, setName] = useState("");
  const [members, setMembers] = useState<string[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const load = async () => {
    const [teams, users] = await Promise.all([
      api.listTeams(),
      // Administrators run the platform; they are never team members.
      api.listInvitees(),
    ]);
    setTeams(teams);
    setUsers(users);
  };
  useAsyncEffect(async () => {
    try {
      await load();
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);
  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    try {
      await fn();
      await load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <h1 className="page-heading">{t("Teams", "الفرق")}</h1>
      <p className="text-sm text-muted">
        {t(
          "Anyone can create a team. Only administrators can change its name, members, or delete it. Changes do not alter existing meeting invitations.",
          "يمكن للجميع إنشاء فرق. يستطيع المسؤول فقط تغيير الاسم أو الأعضاء أو حذف الفريق. لا تتغير دعوات الاجتماعات السابقة.",
        )}
      </p>
      {error && (
        <p role="alert" className="text-warn">
          {error}
        </p>
      )}
      <Panel title={t("Create team", "إنشاء فريق")}>
        <Field label={t("Team name", "اسم الفريق")}>
          <input
            className={inputClass}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </Field>
        <div className="my-3 grid gap-2 md:grid-cols-2">
          {users.map((u) => (
            <label key={u.id} className="text-sm">
              <input
                type="checkbox"
                checked={members.includes(u.account)}
                onChange={(e) =>
                  setMembers((old) =>
                    e.target.checked
                      ? [...old, u.account]
                      : old.filter((a) => a !== u.account),
                  )
                }
              />{" "}
              {u.name}{" "}
              <span dir="ltr" className="text-muted">
                {u.account}
              </span>
            </label>
          ))}
        </div>
        <Button
          disabled={busy || !name.trim()}
          onClick={() =>
            run(async () => {
              await api.createTeam(name, "", members);
              setName("");
              setMembers([]);
            })
          }
        >
          {t("Create team", "إنشاء فريق")}
        </Button>
      </Panel>
      {teams.map((team) => (
        <Panel key={team.id} title={team.name}>
          <p className="text-sm" dir="auto">
            {team.members.map((m) => m.name).join(", ") ||
              t("No members", "لا يوجد أعضاء")}
          </p>
          {user?.is_admin && (
            <div className="mt-3 flex gap-2">
              <Button
                variant="secondary"
                disabled={busy}
                onClick={() => {
                  const name = prompt(t("Team name", "اسم الفريق"), team.name);
                  if (name)
                    run(() =>
                      request(`/api/teams/${team.id}`, {
                        method: "PATCH",
                        body: JSON.stringify({ name }),
                      }),
                    );
                }}
              >
                {t("Rename", "إعادة التسمية")}
              </Button>
              <Button
                variant="secondary"
                disabled={busy}
                onClick={() => {
                  const value = prompt(
                    t(
                      "Member accounts, separated by commas",
                      "حسابات الأعضاء مفصولة بفواصل",
                    ),
                    team.member_accounts.join(", "),
                  );
                  if (value !== null)
                    run(() =>
                      api.setTeamMembers(
                        team.id,
                        value
                          .split(",")
                          .map((a) => a.trim())
                          .filter(Boolean),
                      ),
                    );
                }}
              >
                {t("Edit membership", "تعديل العضوية")}
              </Button>
              <Button
                variant="danger"
                disabled={busy}
                onClick={() => {
                  if (confirm(t("Delete team?", "حذف الفريق؟")))
                    run(() => api.deleteTeam(team.id));
                }}
              >
                {t("Delete", "حذف")}
              </Button>
            </div>
          )}
        </Panel>
      ))}
    </>
  );
}
