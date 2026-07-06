import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { toast } from "sonner";

export default function Login() {
  const { login } = useAuth();
  const nav = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);

  const onSubmit = async (e) => {
    e.preventDefault();
    setBusy(true);
    try {
      await login(email, password);
      toast.success("Welcome back");
      nav("/app");
    } catch (err) {
      toast.error(err?.response?.data?.detail || "Login failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen bg-background text-foreground flex items-center justify-center px-4 relative">
      <div className="absolute inset-0 grid-bg opacity-30" />
      <form onSubmit={onSubmit} className="relative w-full max-w-sm card-surface p-8" data-testid="login-form">
        <div className="mb-6">
          <div className="w-10 h-10 rounded-lg bg-accent text-black flex items-center justify-center font-heading font-bold mb-4">M</div>
          <h1 className="font-heading text-2xl font-semibold tracking-tight">Welcome back</h1>
          <p className="text-sm text-muted-foreground mt-1">Log in to keep the momentum.</p>
        </div>
        <label className="block text-xs uppercase tracking-widest text-muted-foreground mb-1">Email</label>
        <input
          data-testid="login-email-input"
          type="email"
          required
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          className="w-full mb-4 bg-surface border border-border rounded-md px-3 py-2 focus:outline-none focus:ring-2 focus:ring-accent"
        />
        <label className="block text-xs uppercase tracking-widest text-muted-foreground mb-1">Password</label>
        <input
          data-testid="login-password-input"
          type="password"
          required
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          className="w-full mb-6 bg-surface border border-border rounded-md px-3 py-2 focus:outline-none focus:ring-2 focus:ring-accent"
        />
        <button
          data-testid="login-submit-btn"
          disabled={busy}
          className="w-full bg-accent text-black font-medium py-2.5 rounded-md hover:bg-brand-hover transition-colors disabled:opacity-60"
        >
          {busy ? "Signing in…" : "Sign in"}
        </button>
        <p className="mt-4 text-sm text-muted-foreground text-center">
          New here?{" "}
          <Link data-testid="login-to-register-link" to="/register" className="text-accent hover:underline">Create an account</Link>
        </p>
      </form>
    </div>
  );
}
