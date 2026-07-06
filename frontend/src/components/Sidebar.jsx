import { NavLink } from "react-router-dom";
import {
  SquaresFour, ListChecks, Flame, Gift, Timer, ChartLineUp, Sparkle, GearSix
} from "@phosphor-icons/react";

const items = [
  { to: "/app", label: "Dashboard", icon: SquaresFour, end: true, testid: "nav-dashboard" },
  { to: "/app/tasks", label: "Tasks", icon: ListChecks, testid: "nav-tasks" },
  { to: "/app/habits", label: "Habits", icon: Flame, testid: "nav-habits" },
  { to: "/app/focus", label: "Deep Work", icon: Timer, testid: "nav-focus" },
  { to: "/app/rewards", label: "Rewards", icon: Gift, testid: "nav-rewards" },
  { to: "/app/analytics", label: "Analytics", icon: ChartLineUp, testid: "nav-analytics" },
  { to: "/app/coach", label: "AI Coach", icon: Sparkle, testid: "nav-coach" },
  { to: "/app/settings", label: "Settings", icon: GearSix, testid: "nav-settings" },
];

export default function Sidebar() {
  return (
    <aside className="w-64 border-r border-border bg-paper hidden md:flex flex-col p-4 gap-1 sticky top-0 h-screen">
      <div className="px-2 py-3 mb-2">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded-lg bg-accent text-black flex items-center justify-center font-heading font-bold">M</div>
          <div>
            <div className="font-heading font-semibold tracking-tight">Momentum</div>
            <div className="text-[10px] tracking-[0.2em] uppercase text-muted-foreground">Focus. Play. Win.</div>
          </div>
        </div>
      </div>
      <nav className="flex flex-col gap-1">
        {items.map((it) => {
          const Icon = it.icon;
          return (
            <NavLink
              key={it.to}
              to={it.to}
              end={it.end}
              data-testid={it.testid}
              className={({ isActive }) =>
                `flex items-center gap-3 px-3 py-2 rounded-md text-sm transition-all ${
                  isActive
                    ? "bg-surface text-foreground border-l-2 border-accent font-medium"
                    : "text-muted-foreground hover:text-foreground hover:bg-surface"
                }`
              }
            >
              <Icon size={18} weight="regular" />
              <span>{it.label}</span>
            </NavLink>
          );
        })}
      </nav>
      <div className="mt-auto p-3 rounded-lg border border-border bg-surface/60">
        <div className="overline mb-1">Tip</div>
        <p className="text-xs text-muted-foreground leading-relaxed">
          Complete a task to earn XP. Spend XP in the Rewards Shop.
        </p>
      </div>
    </aside>
  );
}
