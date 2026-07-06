import { useEffect, useRef, useState } from "react";
import api from "../lib/api";
import { toast } from "sonner";
import { PaperPlaneTilt, Sparkle } from "@phosphor-icons/react";

export default function AICoach() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [review, setReview] = useState("");
  const bottomRef = useRef();

  useEffect(() => {
    api.get("/ai/messages").then((r) => setMessages(r.data));
  }, []);
  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  const send = async (e) => {
    e.preventDefault();
    if (!input.trim() || busy) return;
    const text = input;
    setInput("");
    setMessages((m) => [...m, { id: `u-${Date.now()}`, role: "user", content: text, at: new Date().toISOString() }]);
    setBusy(true);
    try {
      const { data } = await api.post("/ai/chat", { message: text });
      setMessages((m) => [...m, { id: `a-${Date.now()}`, role: "assistant", content: data.reply, at: new Date().toISOString() }]);
    } catch { toast.error("AI unavailable"); }
    finally { setBusy(false); }
  };

  const eveningReview = async () => {
    setBusy(true);
    try {
      const { data } = await api.post("/ai/evening-review");
      setReview(data.review);
    } catch { toast.error("AI unavailable"); }
    finally { setBusy(false); }
  };

  return (
    <div data-testid="coach-page" className="space-y-6 h-full flex flex-col">
      <div className="flex items-end justify-between gap-4 flex-wrap">
        <div>
          <div className="overline flex items-center gap-2"><Sparkle size={12} className="text-accent" /> AI Coach</div>
          <h1 className="font-heading text-3xl tracking-tight mt-1">Your personal productivity mentor.</h1>
        </div>
        <button
          data-testid="evening-review-btn"
          onClick={eveningReview}
          disabled={busy}
          className="bg-surface border border-border px-4 py-2 rounded-md text-sm hover:bg-surface-hover disabled:opacity-60"
        >
          {busy ? "…" : "Generate evening review"}
        </button>
      </div>

      {review && (
        <div className="card-surface p-5" data-testid="review-panel">
          <div className="overline mb-2">Today&apos;s review</div>
          <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed">{review}</pre>
        </div>
      )}

      <div className="card-surface p-5 flex-1 flex flex-col min-h-[400px]">
        <div className="flex-1 overflow-auto space-y-4 pr-1">
          {messages.length === 0 && (
            <div className="text-sm text-muted-foreground">
              Ask anything. Try: <em>&quot;Why do I keep pushing my writing task?&quot;</em> or <em>&quot;Give me a 90-minute plan.&quot;</em>
            </div>
          )}
          {messages.map((m) => (
            <div key={m.id} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`} data-testid={`msg-${m.role}`}>
              <div className={`max-w-[85%] rounded-lg px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap ${
                m.role === "user" ? "bg-accent text-black" : "bg-surface border border-border"
              }`}>
                {m.content}
              </div>
            </div>
          ))}
          {busy && <div className="text-xs text-muted-foreground">Coach is thinking…</div>}
          <div ref={bottomRef} />
        </div>

        <form onSubmit={send} className="mt-4 flex gap-2" data-testid="chat-form">
          <input
            data-testid="chat-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Message your coach…"
            className="flex-1 bg-surface border border-border rounded-md px-3 py-2 focus:outline-none focus:ring-2 focus:ring-accent"
          />
          <button
            data-testid="chat-send-btn"
            disabled={busy || !input.trim()}
            className="bg-accent text-black font-medium px-4 py-2 rounded-md hover:bg-brand-hover transition-colors disabled:opacity-60 inline-flex items-center gap-2"
          >
            <PaperPlaneTilt size={14} weight="fill" /> Send
          </button>
        </form>
      </div>
    </div>
  );
}
