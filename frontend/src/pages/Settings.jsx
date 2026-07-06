import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";

export default function Settings() {
  const { user } = useAuth();
  const { theme, setTheme } = useTheme();

  return (
    <div data-testid="settings-page" className="space-y-8 max-w-2xl">
      <div>
        <div className="overline">Settings</div>
        <h1 className="font-heading text-3xl tracking-tight mt-1">Personalize your Momentum.</h1>
      </div>

      <div className="card-surface p-6 space-y-4">
        <div>
          <div className="overline mb-1">Account</div>
          <div className="font-medium">{user?.name}</div>
          <div className="text-sm text-muted-foreground">{user?.email}</div>
        </div>
        <div className="grid grid-cols-2 gap-4 pt-4 border-t border-border">
          <Stat label="XP balance" value={user?.xp_balance ?? 0} />
          <Stat label="Total earned" value={user?.xp_earned_total ?? 0} />
        </div>
      </div>

      <div className="card-surface p-6">
        <div className="overline mb-3">Theme</div>
        <div className="flex gap-2">
          {["light", "dark"].map((t) => (
            <button
              key={t}
              data-testid={`theme-${t}-btn`}
              onClick={() => setTheme(t)}
              className={`px-4 py-2 rounded-md border text-sm capitalize transition-colors ${
                theme === t ? "bg-accent text-black border-transparent" : "border-border hover:bg-surface"
              }`}
            >
              {t}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

function Stat({ label, value }) {
  return (
    <div>
      <div className="overline">{label}</div>
      <div className="stat-num text-2xl mt-1">{value}</div>
    </div>
  );
}
