import { useEffect, useState } from "react";
import api from "../lib/api";
import { toast } from "sonner";
import { Plus, Trash, CheckCircle, Circle } from "@phosphor-icons/react";

const DIFFS = ["easy", "medium", "hard", "deep"];
const PRIOS = ["p1", "p2", "p3", "p4"];

export default function Tasks() {
  const [tasks, setTasks] = useState([]);
  const [form, setForm] = useState({ title: "", project: "Inbox", priority: "p3", difficulty: "medium", estimated_minutes: 30, due_date: "" });
  const [filter, setFilter] = useState("all");

  const load = async () => {
    const { data } = await api.get("/tasks");
    setTasks(data);
  };
  useEffect(() => { load(); }, []);

  const add = async (e) => {
    e.preventDefault();
    if (!form.title.trim()) return;
    try {
      const payload = { ...form };
      if (!payload.due_date) delete payload.due_date;
      await api.post("/tasks", payload);
      setForm({ ...form, title: "" });
      toast.success("Task added");
      load();
    } catch { toast.error("Could not create task"); }
  };

  const complete = async (id) => {
    const { data } = await api.post(`/tasks/${id}/complete`);
    toast.success(`+${data.xp_awarded} XP earned`);
    load();
  };

  const del = async (id) => {
    await api.delete(`/tasks/${id}`);
    load();
  };

  const columns = ["todo", "in_progress", "done"];
  const grouped = { todo: [], in_progress: [], done: [] };
  tasks.forEach((t) => grouped[t.status || "todo"].push(t));

  const visible = filter === "all" ? tasks : tasks.filter((t) => t.status === filter);

  return (
    <div data-testid="tasks-page" className="space-y-8">
      <div className="flex items-end justify-between gap-4 flex-wrap">
        <div>
          <div className="overline">Tasks</div>
          <h1 className="font-heading text-3xl tracking-tight mt-1">Your work, gamified.</h1>
        </div>
        <div className="flex items-center gap-2 text-xs">
          {["all", "todo", "in_progress", "done"].map((k) => (
            <button
              key={k}
              data-testid={`filter-${k}`}
              onClick={() => setFilter(k)}
              className={`px-3 py-1.5 rounded-md border transition-colors ${filter === k ? "bg-accent text-black border-transparent" : "border-border hover:bg-surface"}`}
            >
              {k.replace("_", " ")}
            </button>
          ))}
        </div>
      </div>

      <form onSubmit={add} className="card-surface p-4 flex flex-wrap gap-3 items-end" data-testid="new-task-form">
        <div className="flex-1 min-w-[200px]">
          <label className="overline block mb-1">Task title</label>
          <input
            data-testid="task-title-input"
            value={form.title}
            onChange={(e) => setForm({ ...form, title: e.target.value })}
            placeholder="Ship the landing page redesign"
            className="w-full bg-surface border border-border rounded-md px-3 py-2 focus:outline-none focus:ring-2 focus:ring-accent"
          />
        </div>
        <Select label="Project" value={form.project} onChange={(v) => setForm({ ...form, project: v })} options={["Inbox", "Work", "Personal", "Learning"]} testid="task-project" />
        <Select label="Priority" value={form.priority} onChange={(v) => setForm({ ...form, priority: v })} options={PRIOS} testid="task-priority" />
        <Select label="Difficulty" value={form.difficulty} onChange={(v) => setForm({ ...form, difficulty: v })} options={DIFFS} testid="task-difficulty" />
        <div>
          <label className="overline block mb-1">Est. min</label>
          <input
            data-testid="task-est-input"
            type="number"
            min="5"
            max="240"
            value={form.estimated_minutes}
            onChange={(e) => setForm({ ...form, estimated_minutes: Number(e.target.value) })}
            className="w-20 bg-surface border border-border rounded-md px-3 py-2"
          />
        </div>
        <button data-testid="task-add-btn" className="bg-accent text-black font-medium px-4 py-2 rounded-md hover:bg-brand-hover transition-colors inline-flex items-center gap-2">
          <Plus size={14} weight="bold" /> Add task
        </button>
      </form>

      {filter === "all" ? (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {columns.map((col) => (
            <div key={col} className="card-surface p-4" data-testid={`col-${col}`}>
              <div className="flex items-center justify-between mb-3">
                <div className="overline">{col.replace("_", " ")}</div>
                <span className="font-mono text-xs text-muted-foreground">{grouped[col].length}</span>
              </div>
              <div className="space-y-2">
                {grouped[col].length === 0 && <div className="text-xs text-muted-foreground py-4">Nothing here.</div>}
                {grouped[col].map((t) => (
                  <TaskRow key={t.id} t={t} onComplete={complete} onDelete={del} />
                ))}
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="card-surface p-4">
          <div className="space-y-2">
            {visible.length === 0 && <div className="text-xs text-muted-foreground py-4">Nothing here.</div>}
            {visible.map((t) => <TaskRow key={t.id} t={t} onComplete={complete} onDelete={del} />)}
          </div>
        </div>
      )}
    </div>
  );
}

function Select({ label, value, onChange, options, testid }) {
  return (
    <div>
      <label className="overline block mb-1">{label}</label>
      <select
        data-testid={testid}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="bg-surface border border-border rounded-md px-3 py-2 focus:outline-none focus:ring-2 focus:ring-accent"
      >
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </div>
  );
}

function TaskRow({ t, onComplete, onDelete }) {
  const isDone = t.status === "done";
  return (
    <div className={`flex items-center gap-3 p-3 rounded-md border border-border hover:bg-surface transition-colors ${isDone ? "opacity-70" : ""}`}>
      <button
        data-testid={`task-toggle-${t.id}`}
        onClick={() => !isDone && onComplete(t.id)}
        className="flex-shrink-0"
        aria-label="Complete"
      >
        {isDone ? <CheckCircle size={20} weight="fill" className="text-emerald-500" /> : <Circle size={20} className="text-muted-foreground hover:text-accent" />}
      </button>
      <div className="min-w-0 flex-1">
        <div className={`text-sm ${isDone ? "line-through text-muted-foreground" : "font-medium"}`}>{t.title}</div>
        <div className="text-xs text-muted-foreground">
          {t.project} · {t.priority.toUpperCase()} · {t.difficulty} · ~{t.estimated_minutes || 30}min
          {t.xp_awarded > 0 && <span className="ml-2 text-accent">+{t.xp_awarded} XP</span>}
        </div>
      </div>
      <button data-testid={`task-delete-${t.id}`} onClick={() => onDelete(t.id)} className="p-1.5 rounded-md text-muted-foreground hover:text-destructive hover:bg-surface">
        <Trash size={14} />
      </button>
    </div>
  );
}
