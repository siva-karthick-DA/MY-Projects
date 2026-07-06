import { useEffect, useState } from "react";
import api from "../lib/api";
import { toast } from "sonner";
import { Plus, Flame, Check, Trash } from "@phosphor-icons/react";

export default function Habits() {
  const [habits, setHabits] = useState([]);
  const [name, setName] = useState("");

  const load = async () => {
    const { data } = await api.get("/habits");
    setHabits(data);
  };
  useEffect(() => { load(); }, []);

  const add = async (e) => {
    e.preventDefault();
    if (!name.trim()) return;
    await api.post("/habits", { name });
    setName("");
    load();
  };

  const check = async (id) => {
    const { data } = await api.post(`/habits/${id}/check`);
    if (data.checked) toast.success(`+${data.xp_awarded ?? 5} XP · habit checked`);
    else toast.info("Habit unchecked");
    load();
  };

  const del = async (id) => {
    await api.delete(`/habits/${id}`);
    load();
  };

  // last 14 days
  const today = new Date();
  const days = Array.from({ length: 14 }, (_, i) => {
    const d = new Date(today); d.setDate(today.getDate() - (13 - i));
    return d.toISOString().slice(0, 10);
  });

  return (
    <div data-testid="habits-page" className="space-y-8">
      <div>
        <div className="overline">Habits</div>
        <h1 className="font-heading text-3xl tracking-tight mt-1">Small wins, compounded.</h1>
      </div>

      <form onSubmit={add} className="card-surface p-4 flex gap-3" data-testid="new-habit-form">
        <input
          data-testid="habit-name-input"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Meditate 10 minutes"
          className="flex-1 bg-surface border border-border rounded-md px-3 py-2 focus:outline-none focus:ring-2 focus:ring-accent"
        />
        <button data-testid="habit-add-btn" className="bg-accent text-black font-medium px-4 py-2 rounded-md hover:bg-brand-hover transition-colors inline-flex items-center gap-2">
          <Plus size={14} weight="bold" /> Add habit
        </button>
      </form>

      <div className="space-y-3">
        {habits.length === 0 && <div className="text-sm text-muted-foreground">No habits yet. Add one above.</div>}
        {habits.map((h) => {
          const dates = new Set((h.checks || []).map((c) => c.date));
          const doneToday = dates.has(today.toISOString().slice(0, 10));
          return (
            <div key={h.id} className="card-surface p-4" data-testid={`habit-${h.id}`}>
              <div className="flex items-center justify-between gap-3 mb-3">
                <div className="min-w-0">
                  <div className="font-medium truncate">{h.name}</div>
                  <div className="text-xs text-muted-foreground flex items-center gap-2 mt-0.5">
                    <Flame size={12} weight="fill" className={h.streak > 0 ? "text-streak" : "text-muted-foreground"} />
                    <span>{h.streak}-day streak</span>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    data-testid={`habit-check-${h.id}`}
                    onClick={() => check(h.id)}
                    className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors inline-flex items-center gap-2 ${
                      doneToday ? "bg-emerald-500/15 text-emerald-500 border border-emerald-500/30" : "bg-accent text-black hover:bg-brand-hover"
                    }`}
                  >
                    <Check size={12} weight="bold" /> {doneToday ? "Done" : "Check"}
                  </button>
                  <button data-testid={`habit-del-${h.id}`} onClick={() => del(h.id)} className="p-1.5 rounded-md text-muted-foreground hover:text-destructive hover:bg-surface">
                    <Trash size={14} />
                  </button>
                </div>
              </div>
              <div className="flex gap-1.5">
                {days.map((d) => (
                  <div
                    key={d}
                    title={d}
                    className={`w-5 h-5 rounded-sm ${dates.has(d) ? "bg-accent" : "bg-surface border border-border"}`}
                  />
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
