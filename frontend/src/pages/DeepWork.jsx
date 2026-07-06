import { useEffect, useRef, useState } from "react";
import api from "../lib/api";
import { toast } from "sonner";
import { Play, Pause, ArrowClockwise, Timer } from "@phosphor-icons/react";

const PRESETS = [
  { label: "Pomodoro", minutes: 25 },
  { label: "Deep 45", minutes: 45 },
  { label: "Deep 90", minutes: 90 },
];

export default function DeepWork() {
  const [minutes, setMinutes] = useState(25);
  const [remaining, setRemaining] = useState(25 * 60);
  const [running, setRunning] = useState(false);
  const [focus, setFocus] = useState(85);
  const intervalRef = useRef(null);

  useEffect(() => { setRemaining(minutes * 60); }, [minutes]);

  useEffect(() => {
    if (!running) return;
    intervalRef.current = setInterval(() => {
      setRemaining((r) => {
        if (r <= 1) {
          clearInterval(intervalRef.current);
          setRunning(false);
          finish();
          return 0;
        }
        return r - 1;
      });
    }, 1000);
    return () => clearInterval(intervalRef.current);
  }, [running, minutes]);

  const finish = async () => {
    try {
      const { data } = await api.post("/sessions", { minutes, focus_score: focus });
      toast.success(`Session logged · +${data.xp_awarded} XP`);
    } catch { toast.error("Could not save session"); }
  };

  const reset = () => { setRunning(false); setRemaining(minutes * 60); };

  const format = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  const pct = 1 - remaining / (minutes * 60);

  return (
    <div data-testid="focus-page" className="space-y-8">
      <div>
        <div className="overline">Deep work</div>
        <h1 className="font-heading text-3xl tracking-tight mt-1">Enter the zone.</h1>
      </div>

      <div className="card-surface p-8 md:p-12 flex flex-col items-center gap-8">
        <div className="flex gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              data-testid={`preset-${p.minutes}`}
              onClick={() => { setMinutes(p.minutes); setRunning(false); }}
              className={`px-4 py-1.5 rounded-full text-xs font-medium border transition-colors ${
                minutes === p.minutes ? "bg-accent text-black border-transparent" : "border-border hover:bg-surface"
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="relative">
          <svg width="240" height="240" className="-rotate-90">
            <circle cx="120" cy="120" r="108" stroke="hsl(var(--border))" strokeWidth="8" fill="none" />
            <circle
              cx="120" cy="120" r="108"
              stroke="#38BDF8"
              strokeWidth="8"
              fill="none"
              strokeLinecap="round"
              strokeDasharray={2 * Math.PI * 108}
              strokeDashoffset={(1 - pct) * 2 * Math.PI * 108}
              style={{ filter: "drop-shadow(0 0 10px rgba(56,189,248,0.6))", transition: "stroke-dashoffset 1s linear" }}
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <Timer size={22} className="text-focus mb-2" />
            <div className="font-mono tabular-nums text-5xl" data-testid="timer-display">{format(remaining)}</div>
            <div className="overline text-[10px] mt-1">{running ? "Focus" : "Ready"}</div>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <button
            data-testid="timer-toggle-btn"
            onClick={() => setRunning((r) => !r)}
            className="bg-accent text-black font-medium px-6 py-2.5 rounded-md hover:bg-brand-hover transition-colors inline-flex items-center gap-2"
          >
            {running ? <><Pause size={16} weight="fill" /> Pause</> : <><Play size={16} weight="fill" /> Start</>}
          </button>
          <button
            data-testid="timer-reset-btn"
            onClick={reset}
            className="border border-border px-4 py-2.5 rounded-md hover:bg-surface transition-colors inline-flex items-center gap-2"
          >
            <ArrowClockwise size={16} /> Reset
          </button>
        </div>

        <div className="w-full max-w-sm">
          <label className="overline block mb-2">Focus score for this session · <span className="text-accent font-mono">{focus}</span></label>
          <input
            data-testid="focus-score-slider"
            type="range" min="0" max="100" value={focus}
            onChange={(e) => setFocus(Number(e.target.value))}
            className="w-full accent-[#F59E0B]"
          />
        </div>
      </div>
    </div>
  );
}
