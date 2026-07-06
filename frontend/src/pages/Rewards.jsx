import { useEffect, useState } from "react";
import api from "../lib/api";
import { toast } from "sonner";
import * as PhIcons from "@phosphor-icons/react";
import { Lightning } from "@phosphor-icons/react";

const tiers = ["small", "medium", "large"];

export default function Rewards() {
  const [catalog, setCatalog] = useState([]);
  const [history, setHistory] = useState([]);
  const [balance, setBalance] = useState(0);

  const load = async () => {
    const [c, h, me] = await Promise.all([
      api.get("/rewards/catalog"),
      api.get("/rewards/history"),
      api.get("/auth/me"),
    ]);
    setCatalog(c.data);
    setHistory(h.data);
    setBalance(me.data.xp_balance);
  };
  useEffect(() => { load(); }, []);

  const redeem = async (id) => {
    try {
      const { data } = await api.post("/rewards/redeem", { reward_id: id });
      toast.success(`Unlocked: ${data.reward_name}`);
      load();
    } catch (e) {
      toast.error(e?.response?.data?.detail || "Could not redeem");
    }
  };

  return (
    <div data-testid="rewards-page" className="space-y-8">
      <div className="flex items-end justify-between flex-wrap gap-3">
        <div>
          <div className="overline">Rewards shop</div>
          <h1 className="font-heading text-3xl tracking-tight mt-1">Trade XP for real-life joy.</h1>
        </div>
        <div className="flex items-center gap-2 px-4 py-2 rounded-full bg-accent/10 border border-accent/30">
          <Lightning size={16} weight="fill" className="text-accent" />
          <span className="font-mono tabular-nums text-accent" data-testid="rewards-balance">{balance} XP available</span>
        </div>
      </div>

      {tiers.map((tier) => (
        <div key={tier}>
          <div className="overline mb-3">{tier} rewards</div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
            {catalog.filter((r) => r.tier === tier).map((r) => {
              const Icon = PhIcons[r.icon] || PhIcons.Gift;
              const affordable = balance >= r.cost;
              return (
                <div key={r.id} className="card-surface p-5 flex flex-col gap-3" data-testid={`reward-${r.id}`}>
                  <div className="flex items-start justify-between">
                    <div className="w-10 h-10 rounded-lg bg-accent/10 flex items-center justify-center">
                      <Icon size={20} className="text-accent" />
                    </div>
                    <div className="text-xs font-mono text-accent tabular-nums">{r.cost} XP</div>
                  </div>
                  <div>
                    <div className="font-medium">{r.name}</div>
                    <div className="text-xs text-muted-foreground mt-1">{r.description}</div>
                  </div>
                  <button
                    data-testid={`redeem-${r.id}`}
                    disabled={!affordable}
                    onClick={() => redeem(r.id)}
                    className={`mt-auto text-sm font-medium py-2 rounded-md transition-colors ${
                      affordable ? "bg-accent text-black hover:bg-brand-hover" : "bg-surface text-muted-foreground cursor-not-allowed border border-border"
                    }`}
                  >
                    {affordable ? "Redeem" : `Need ${r.cost - balance} more XP`}
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      ))}

      <div className="card-surface p-6">
        <div className="overline mb-3">Redemption history</div>
        {history.length === 0 ? (
          <div className="text-sm text-muted-foreground">No rewards claimed yet. Earn some XP and treat yourself.</div>
        ) : (
          <ul className="space-y-2">
            {history.slice(0, 10).map((r) => (
              <li key={r.id} className="flex items-center justify-between text-sm">
                <span>{r.reward_name}</span>
                <span className="font-mono text-xs text-muted-foreground">-{r.cost} XP · {new Date(r.at).toLocaleString()}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
