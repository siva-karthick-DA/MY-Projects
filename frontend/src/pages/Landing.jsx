import { Link, useNavigate } from "react-router-dom";
import { Lightning, Timer, Gift, ChartLineUp, ArrowRight, Sparkle } from "@phosphor-icons/react";
import { useAuth } from "../context/AuthContext";
import { useEffect } from "react";

export default function Landing() {
  const { user } = useAuth();
  const nav = useNavigate();
  useEffect(() => { if (user) nav("/app"); }, [user, nav]);

  return (
    <div className="min-h-screen bg-background text-foreground relative overflow-hidden">
      <div className="absolute inset-0 grid-bg opacity-30 pointer-events-none" />
      <header className="relative z-10 flex items-center justify-between px-6 py-5 md:px-12">
        <div className="flex items-center gap-2">
          <div className="w-9 h-9 rounded-lg bg-accent text-black flex items-center justify-center font-heading font-bold">M</div>
          <div className="font-heading text-lg font-semibold">Momentum</div>
        </div>
        <div className="flex items-center gap-3">
          <Link data-testid="landing-login-link" to="/login" className="text-sm text-muted-foreground hover:text-foreground">Log in</Link>
          <Link data-testid="landing-register-btn" to="/register" className="text-sm bg-accent text-black font-medium px-4 py-2 rounded-md hover:bg-brand-hover transition-colors">Get started</Link>
        </div>
      </header>

      <section className="relative z-10 px-6 md:px-12 pt-16 pb-24 max-w-6xl mx-auto">
        <div className="overline mb-6">A gamified productivity operating system</div>
        <h1 className="font-heading text-5xl sm:text-6xl lg:text-7xl tracking-tighter font-medium leading-[1.02] max-w-4xl">
          Turn every task into <span className="text-accent">momentum</span>. Every hour into <span className="text-focus">XP</span>.
        </h1>
        <p className="mt-6 text-lg text-muted-foreground max-w-2xl leading-relaxed">
          Momentum blends task management, deep-work sessions, habit streaks, and a real-life reward economy —
          coached by an AI that actually knows your patterns.
        </p>
        <div className="mt-10 flex flex-wrap items-center gap-4">
          <Link data-testid="hero-cta-btn" to="/register" className="inline-flex items-center gap-2 bg-accent text-black font-medium px-5 py-3 rounded-md hover:bg-brand-hover transition-colors">
            Start earning XP <ArrowRight size={16} weight="bold" />
          </Link>
          <Link to="/login" className="text-sm text-muted-foreground hover:text-foreground">or log in →</Link>
        </div>

        <div className="mt-20 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            { icon: Lightning, title: "Earn XP", body: "Every completed task and focus session awards XP tuned to difficulty and priority." },
            { icon: Timer, title: "Deep work timer", body: "Pomodoro + focus scoring. Sessions log automatically and boost your streak." },
            { icon: Gift, title: "Reward economy", body: "Spend XP on real rewards — from tea to a full movie night." },
            { icon: Sparkle, title: "AI coach", body: "Personal daily plan, evening review, and pattern-aware nudges from Claude Sonnet 4.5." },
          ].map(({ icon: Icon, title, body }) => (
            <div key={title} className="card-surface p-5">
              <Icon size={22} className="text-accent mb-3" />
              <div className="font-medium mb-1">{title}</div>
              <div className="text-sm text-muted-foreground leading-relaxed">{body}</div>
            </div>
          ))}
        </div>
      </section>

      <footer className="relative z-10 border-t border-border py-6 px-6 md:px-12 text-xs text-muted-foreground">
        Built with focus. Powered by Momentum.
      </footer>
    </div>
  );
}
