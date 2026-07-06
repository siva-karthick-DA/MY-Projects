import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { toast } from "sonner";

export default function Register() {
  const { register } = useAuth();
  const nav = useNavigate();
  const [form, setForm] = useState({ name: "", email: "", password: "" });
  const [busy, setBusy] = useState(false);

  const change = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }));

  const onSubmit = async (e) => {
    e.preventDefault();
    if (form.password.length < 6) return toast.error("Password must be at least 6 characters");
    setBusy(true);
    try {
      await register(form.name, form.email, form.password);
      toast.success("Account created");
      nav("/app");
    } catch (err) {
      toast.error(err?.response?.data?.detail || "Registration failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen bg-background text-foreground flex items-center justify-center px-4 relative">
      <div className="absolute inset-0 grid-bg opacity-30" />
      <form onSubmit={onSubmit} className="relative w-full max-w-sm card-surface p-8" data-testid="register-form">
        <div className="mb-6">
          <div className="w-10 h-10 rounded-lg bg-accent text-black flex items-center justify-center font-heading font-bold mb-4">M</div>
          <h1 className="font-heading text-2xl font-semibold tracking-tight">Create your account</h1>
          <p className="text-sm text-muted-foreground mt-1">Start earning XP for the work that matters.</p>
        </div>
        <label className="block text-xs uppercase tracking-widest text-muted-foreground mb-1">Name</label>
        <input data-testid="register-name-input" required value={form.name} onChange={change("name")}
          className="w-full mb-4 bg-surface border border-border rounded-md px-3 py-2 focus:outline-none focus:ring-2 focus:ring-accent" />
        <label className="block text-xs uppercase tracking-widest text-muted-foreground mb-1">Email</label>
        <input data-testid="register-email-input" type="email" required value={form.email} onChange={change("email")}
          className="w-full mb-4 bg-surface border border-border rounded-md px-3 py-2 focus:outline-none focus:ring-2 focus:ring-accent" />
        <label className="block text-xs uppercase tracking-widest text-muted-foreground mb-1">Password</label>
        <input data-testid="register-password-input" type="password" required value={form.password} onChange={change("password")}
          className="w-full mb-6 bg-surface border border-border rounded-md px-3 py-2 focus:outline-none focus:ring-2 focus:ring-accent" />
        <button data-testid="register-submit-btn" disabled={busy}
          className="w-full bg-accent text-black font-medium py-2.5 rounded-md hover:bg-brand-hover transition-colors disabled:opacity-60">
          {busy ? "Creating…" : "Create account"}
        </button>
        <p className="mt-4 text-sm text-muted-foreground text-center">
          Already have one?{" "}
          <Link data-testid="register-to-login-link" to="/login" className="text-accent hover:underline">Log in</Link>
        </p>
      </form>
    </div>
  );
}
