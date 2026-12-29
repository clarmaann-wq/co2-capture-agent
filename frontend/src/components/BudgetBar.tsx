import React from 'react';
import { Campaign } from '../api/client';

interface Props {
  campaign: Campaign;
}

function Meter({ label, value, max, display }: { label: string; value: number; max: number; display: string }) {
  const pct = Math.min(100, Math.max(0, max > 0 ? (value / max) * 100 : 0));
  const color = pct >= 90 ? 'var(--rose)' : pct >= 70 ? 'var(--amber)' : 'var(--accent)';
  return (
    <div style={{ flex: 1, minWidth: 150 }}>
      <div className="space-between" style={{ fontSize: 11.5, marginBottom: 4 }}>
        <span className="muted">{label}</span>
        <span className="mono" style={{ fontWeight: 600 }}>
          {display}
        </span>
      </div>
      <div style={{ height: 6, background: 'var(--bg)', borderRadius: 999, overflow: 'hidden', border: '1px solid var(--border)' }}>
        <div style={{ width: `${pct}%`, height: '100%', background: color, transition: 'width 0.3s ease' }} />
      </div>
    </div>
  );
}

export const BudgetBar: React.FC<Props> = ({ campaign }) => {
  const b = campaign.budgets;
  return (
    <div className="card" style={{ display: 'flex', flexWrap: 'wrap', gap: 18, alignItems: 'center' }}>
      <Meter
        label="Iterations"
        value={campaign.current_iteration}
        max={b.max_iterations}
        display={`${campaign.current_iteration} / ${b.max_iterations}`}
      />
      <Meter
        label="Tier 2A DFT Jobs"
        value={campaign.total_tier2_jobs}
        max={b.max_tier2_jobs}
        display={`${campaign.total_tier2_jobs} / ${b.max_tier2_jobs}`}
      />
      <Meter
        label="LLM Spend"
        value={campaign.total_llm_usd}
        max={b.max_llm_usd}
        display={`$${campaign.total_llm_usd.toFixed(3)} / $${b.max_llm_usd.toFixed(2)}`}
      />
      <Meter
        label="Plateau Counter"
        value={campaign.plateau_counter}
        max={b.hypervolume_plateau_iters}
        display={`${campaign.plateau_counter} / ${b.hypervolume_plateau_iters}`}
      />
      <div style={{ minWidth: 130, textAlign: 'right' }}>
        <div className="muted" style={{ fontSize: 11.5 }}>
          Best Pareto HV
        </div>
        <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: 'var(--accent)' }}>
          {campaign.best_hypervolume.toFixed(4)}
        </div>
      </div>
    </div>
  );
};
