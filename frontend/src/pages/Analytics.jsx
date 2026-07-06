import { useEffect, useState } from "react";
import api from "../lib/api";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Line, LineChart } from "recharts";

export default function Analytics() {
  const [stats, setStats] = useState(null);

  useEffect(() => {
    api.get("/stats/dashboard").then((r) => setStats(r.data));
  }, []);

  if (!stats) return <div className="text-muted-foreground">Loading…</div>;

  return (
    <div data-testid="analytics-page" className="space-y-8">
      <div>
        <div className="overline">Analytics</div>
        <h1 className="font-heading text-3xl tracking-tight mt-1">Patterns, not just numbers.</h1>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <Big label="Productivity" value={stats.productivity_score} suffix="/100" testid="a-prod" />
        <Big label="Streak" value={stats.streak} suffix="d" testid="a-streak" />
        <Big label="Focus (week)" value={stats.focus_minutes_week} suffix="m" testid="a-focus-week" />
        <Big label="Total XP earned" value={stats.xp_earned_total} suffix="XP" testid="a-xp-total" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card-surface p-6" data-testid="chart-tasks-bar">
          <div className="overline mb-1">Tasks completed · last 7 days</div>
          <div className="h-64">
            <ResponsiveContainer>
              <BarChart data={stats.series_7d}>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                <XAxis dataKey="label" stroke="hsl(var(--muted-foreground))" fontSize={11} axisLine={false} tickLine={false} />
                <YAxis stroke="hsl(var(--muted-foreground))" fontSize={11} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: "hsl(var(--card))", border: "1px solid hsl(var(--border))", borderRadius: 8 }} />
                <Bar dataKey="tasks" fill="#F59E0B" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card-surface p-6" data-testid="chart-focus-line">
          <div className="overline mb-1">Focus minutes · last 7 days</div>
          <div className="h-64">
            <ResponsiveContainer>
              <LineChart data={stats.series_7d}>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                <XAxis dataKey="label" stroke="hsl(var(--muted-foreground))" fontSize={11} axisLine={false} tickLine={false} />
                <YAxis stroke="hsl(var(--muted-foreground))" fontSize={11} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: "hsl(var(--card))", border: "1px solid hsl(var(--border))", borderRadius: 8 }} />
                <Line type="monotone" dataKey="minutes" stroke="#38BDF8" strokeWidth={2.5} dot={{ r: 4, fill: "#38BDF8" }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}

function Big({ label, value, suffix, testid }) {
  return (
    <div className="card-surface p-5" data-testid={testid}>
      <div className="overline">{label}</div>
      <div className="stat-num text-3xl md:text-4xl mt-2">{value}<span className="text-muted-foreground text-lg ml-1">{suffix}</span></div>
    </div>
  );
}
