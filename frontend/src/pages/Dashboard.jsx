import { useEffect, useState } from "react";
import api from "../lib/api";
import ScoreRing from "../components/ScoreRing";
import { Flame, Timer, Lightning, CheckCircle, Sparkle } from "@phosphor-icons/react";
import { useAuth } from "../context/AuthContext";
import { AreaChart, Area, XAxis, Tooltip, ResponsiveContainer, CartesianGrid } from "recharts";
import { toast } from "sonner";

export default function Dashboard() {
  const { user } = useAuth();
  const [stats, setStats] = useState(null);
  const [tasks, setTasks] = useState([]);
  const [plan, setPlan] = useState("");
  const [planning, setPlanning] = useState(false);

  const load = async () => {
    const [s, t] = await Promise.all([
      api.get("/stats/dashboard"),
      api.get("/tasks", { params: { status_filter: "todo" } }),
    ]);
    setStats(s.data);
    setTasks(t.data);
  };
  useEffect(() => { load(); }, []);

  const completeTask = async (id) => {
    try {
      const { data } = await api.post(`/tasks/${id}/complete`);
      toast.success(`+${data.xp_awarded} XP earned`);
      load();
    } catch (e) {
      toast.error("Could not complete task");
    }
  };

  const generatePlan = async () => {
    setPlanning(true);
    try {
      const { data } = await api.post("/ai/plan-day");
      setPlan(data.plan);
    } catch {
      toast.error("AI is unavailable");
    } finally { setPlanning(false); }
  };

  if (!stats) return <div className="text-muted-foreground">Loading dashboard…</div>;

  const nextTask = tasks.slice().sort((a, b) => (a.priority || "p4").localeCompare(b.priority || "p4"))[0];

  return (
    <div data-testid="dashboard-page" className="space-y-8">
      <div>
        <div className="overline mb-1">Today</div>
        <h1 className="font-heading text-3xl md:text-4xl tracking-tight">
          {user?.name ? `Hi, ${user.name.split(" ")[0]}.` : "Welcome back."} <span className="text-muted-foreground">Let&apos;s build momentum.</span>
        </h1>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-4 card-surface p-6 flex flex-col items-center justify-center" data-testid="productivity-score-card">
          <ScoreRing value={stats.productivity_score} label="Prod. Score" />
          <div className="mt-4 flex items-center gap-2 text-sm text-muted-foreground">
            <CheckCircle size={14} /> {stats.today_done} tasks today
          </div>
        </div>

        <div className="lg:col-span-4 grid grid-cols-2 gap-4">
          <Stat title="XP Balance" value={stats.xp_balance} icon={<Lightning size={16} className="text-accent" weight="fill" />} testid="stat-xp" />
          <Stat title="Streak" value={`${stats.streak}d`} icon={<Flame size={16} className="text-streak" weight="fill" />} testid="stat-streak" />
          <Stat title="Focus (today)" value={`${stats.focus_minutes_today}m`} icon={<Timer size={16} className="text-focus" />} testid="stat-focus-today" />
          <Stat title="Completion" value={`${stats.completion_rate}%`} icon={<CheckCircle size={16} className="text-emerald-500" />} testid="stat-completion" />
        </div>

        <div className="lg:col-span-4 card-surface p-6" data-testid="chart-7d-card">
          <div className="flex items-center justify-between mb-3">
            <div className="overline">Last 7 days</div>
            <div className="text-xs text-muted-foreground">Tasks completed</div>
          </div>
          <div className="h-32">
            <ResponsiveContainer>
              <AreaChart data={stats.series_7d}>
                <defs>
                  <linearGradient id="g1" x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0%" stopColor="#F59E0B" stopOpacity={0.6} />
                    <stop offset="100%" stopColor="#F59E0B" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                <XAxis dataKey="label" stroke="hsl(var(--muted-foreground))" fontSize={11} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{ background: "hsl(var(--card))", border: "1px solid hsl(var(--border))", borderRadius: 8, fontSize: 12 }}
                />
                <Area type="monotone" dataKey="tasks" stroke="#F59E0B" fill="url(#g1)" strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 card-surface p-6" data-testid="next-tasks-card">
          <div className="flex items-center justify-between mb-4">
            <div>
              <div className="overline">Suggested next</div>
              <h3 className="font-heading text-xl mt-1">Your priority queue</h3>
            </div>
            <a href="/app/tasks" className="text-xs text-accent hover:underline">View all →</a>
          </div>
          {tasks.length === 0 ? (
            <div className="text-sm text-muted-foreground">No open tasks. Create one to get moving.</div>
          ) : (
            <ul className="space-y-2">
              {tasks.slice(0, 6).map((t) => (
                <li key={t.id} className="flex items-center justify-between gap-3 p-3 rounded-md border border-border hover:bg-surface transition-colors">
                  <div className="flex items-center gap-3 min-w-0">
                    <span className={`w-2 h-2 rounded-full flex-shrink-0 ${priorityDot(t.priority)}`} />
                    <div className="truncate">
                      <div className="text-sm font-medium truncate">{t.title}</div>
                      <div className="text-xs text-muted-foreground">{t.project} · {t.difficulty} · ~{t.estimated_minutes || 30}min</div>
                    </div>
                  </div>
                  <button
                    data-testid={`complete-task-${t.id}`}
                    onClick={() => completeTask(t.id)}
                    className="text-xs bg-accent text-black px-3 py-1.5 rounded-md hover:bg-brand-hover transition-colors"
                  >
                    Complete
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="card-surface p-6" data-testid="ai-plan-card">
          <div className="flex items-center justify-between mb-3">
            <div>
              <div className="overline flex items-center gap-2"><Sparkle size={12} className="text-accent" /> AI Coach</div>
              <h3 className="font-heading text-xl mt-1">Plan my day</h3>
            </div>
            <button
              data-testid="ai-plan-btn"
              onClick={generatePlan}
              disabled={planning}
              className="text-xs bg-accent text-black px-3 py-1.5 rounded-md hover:bg-brand-hover transition-colors disabled:opacity-60"
            >
              {planning ? "Thinking…" : "Generate"}
            </button>
          </div>
          {!plan ? (
            <p className="text-sm text-muted-foreground leading-relaxed">
              Tap generate to get a personalized time-blocked plan based on your open tasks, energy, and history.
              {nextTask && <> Suggested next task: <span className="text-foreground">{nextTask.title}</span>.</>}
            </p>
          ) : (
            <pre className="text-sm whitespace-pre-wrap font-sans leading-relaxed">{plan}</pre>
          )}
        </div>
      </div>
    </div>
  );
}

function priorityDot(p) {
  return {
    p1: "bg-red-500",
    p2: "bg-accent",
    p3: "bg-sky-500",
    p4: "bg-muted-foreground",
  }[p] || "bg-muted-foreground";
}

function Stat({ title, value, icon, testid }) {
  return (
    <div className="card-surface p-4" data-testid={testid}>
      <div className="flex items-center justify-between">
        <div className="overline">{title}</div>
        {icon}
      </div>
      <div className="stat-num text-3xl mt-2">{value}</div>
    </div>
  );
}
