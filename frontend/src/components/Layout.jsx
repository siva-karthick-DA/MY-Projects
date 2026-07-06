import { Outlet, useNavigate } from "react-router-dom";
import Sidebar from "./Sidebar";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";
import { Sun, Moon, SignOut, Lightning } from "@phosphor-icons/react";
import { useEffect } from "react";
import api from "../lib/api";
import { useState } from "react";

export default function Layout() {
  const { user, logout, setUser } = useAuth();
  const { theme, toggle } = useTheme();
  const nav = useNavigate();
  const [bal, setBal] = useState(user?.xp_balance || 0);

  useEffect(() => {
    const refresh = async () => {
      try {
        const { data } = await api.get("/auth/me");
        setUser(data);
        setBal(data.xp_balance);
      } catch { /* ignore */ }
    };
    refresh();
    const i = setInterval(refresh, 15000);
    return () => clearInterval(i);
  }, [setUser]);

  return (
    <div className="min-h-screen flex bg-background text-foreground relative">
      <Sidebar />
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-16 border-b border-border sticky top-0 z-40 backdrop-blur-xl bg-background/70 flex items-center justify-between px-6">
          <div className="flex items-center gap-3">
            <span className="overline">Momentum</span>
            <span className="text-muted-foreground text-sm hidden sm:inline">/ {(new Date()).toLocaleDateString(undefined, { weekday: "long", month: "short", day: "numeric" })}</span>
          </div>
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-accent/10 border border-accent/30" data-testid="xp-balance-pill">
              <Lightning size={14} weight="fill" className="text-accent" />
              <span className="font-mono text-sm tabular-nums text-accent">{bal ?? 0} XP</span>
            </div>
            <button
              data-testid="theme-toggle-btn"
              onClick={toggle}
              className="w-9 h-9 rounded-md border border-border hover:bg-surface transition-colors flex items-center justify-center"
              aria-label="Toggle theme"
            >
              {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
            </button>
            <button
              data-testid="logout-btn"
              onClick={() => { logout(); nav("/login"); }}
              className="w-9 h-9 rounded-md border border-border hover:bg-surface transition-colors flex items-center justify-center"
              aria-label="Log out"
            >
              <SignOut size={16} />
            </button>
          </div>
        </header>
        <main className="flex-1 overflow-auto p-6 lg:p-10 relative">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
