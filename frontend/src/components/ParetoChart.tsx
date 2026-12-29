import React, { useState } from 'react';
import { MoleculeRecord } from '../api/client';

interface Props {
  molecules: MoleculeRecord[];
  regime: 'liquid_solvent' | 'host_guest';
  selectedId: string | null;
  onSelect: (mol: MoleculeRecord) => void;
}

const AXES_BY_REGIME: Record<string, Array<{ key: string; label: string }>> = {
  liquid_solvent: [
    { key: 'working_capacity', label: 'Working Capacity (norm)' },
    { key: 'selectivity', label: 'CO2 Selectivity (norm)' },
    { key: 'regen_sweet_spot', label: 'Regen Sweet-Spot (norm)' },
    { key: 'low_volatility', label: 'Low Volatility (norm)' },
    { key: 'synthesizability', label: 'Synthesizability (SA)' },
  ],
  host_guest: [
    { key: 'affinity_sweet_spot', label: 'Binding Sweet-Spot (norm)' },
    { key: 'selectivity_delta_e', label: 'Selectivity DeltaE (norm)' },
    { key: 'synthesizability', label: 'Synthesizability (SA)' },
  ],
};

export const ParetoChart: React.FC<Props> = ({ molecules, regime, selectedId, onSelect }) => {
  const axes = AXES_BY_REGIME[regime] || AXES_BY_REGIME.liquid_solvent;
  const [xKey, setXKey] = useState(axes[0].key);
  const [yKey, setYKey] = useState(axes[1].key);
  const [hovered, setHovered] = useState<MoleculeRecord | null>(null);

  const pts = molecules.filter((m) => m.properties?.objectives);

  const W = 520;
  const H = 290;
  const pad = { top: 18, right: 20, bottom: 38, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const toX = (v: number) => pad.left + Math.max(0, Math.min(1, v)) * plotW;
  const toY = (v: number) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;

  return (
    <div className="card">
      <div className="card-title">
        <span>Multi-Objective Pareto Front vs. Industrial Baselines</span>
        <div className="row" style={{ gap: 6 }}>
          <select className="select" style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }} value={xKey} onChange={(e) => setXKey(e.target.value)}>
            {axes.map((a) => (
              <option key={a.key} value={a.key}>
                X: {a.label}
              </option>
            ))}
          </select>
          <select className="select" style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }} value={yKey} onChange={(e) => setYKey(e.target.value)}>
            {axes.map((a) => (
              <option key={a.key} value={a.key}>
                Y: {a.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.25, 0.5, 0.75, 1.0].map((t) => (
          <g key={t}>
            <line x1={pad.left} y1={toY(t)} x2={W - pad.right} y2={toY(t)} stroke="#1e2b3a" strokeWidth={1} />
            <line x1={toX(t)} y1={pad.top} x2={toX(t)} y2={H - pad.bottom} stroke="#1e2b3a" strokeWidth={1} />
            <text x={pad.left - 8} y={toY(t) + 4} textAnchor="end" fill="#8ea3ba" fontSize={10}>
              {t.toFixed(2)}
            </text>
            <text x={toX(t)} y={H - pad.bottom + 14} textAnchor="middle" fill="#8ea3ba" fontSize={10}>
              {t.toFixed(2)}
            </text>
          </g>
        ))}

        <text x={pad.left + plotW / 2} y={H - 5} textAnchor="middle" fill="#8ea3ba" fontSize={11}>
          {axes.find((a) => a.key === xKey)?.label || xKey}
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fill="#8ea3ba"
          fontSize={11}
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
        >
          {axes.find((a) => a.key === yKey)?.label || yKey}
        </text>

        {pts.map((m) => {
          const objs = m.properties.objectives || {};
          const cx = toX(objs[xKey] ?? 0);
          const cy = toY(objs[yKey] ?? 0);
          const isSel = m.id === selectedId;
          const fill = m.is_baseline ? '#60a5fa' : m.pareto_rank === 1 ? '#2dd4bf' : '#64748b';
          const r = isSel ? 7.5 : m.pareto_rank === 1 || m.is_baseline ? 5.5 : 4;
          return (
            <circle
              key={m.id}
              cx={cx}
              cy={cy}
              r={r}
              fill={fill}
              fillOpacity={0.9}
              stroke={isSel ? '#ffffff' : '#0b1118'}
              strokeWidth={isSel ? 2 : 1}
              style={{ cursor: 'pointer' }}
              onClick={() => onSelect(m)}
              onMouseEnter={() => setHovered(m)}
              onMouseLeave={() => setHovered(null)}
            />
          );
        })}
      </svg>

      <div className="space-between" style={{ marginTop: 8, fontSize: 12 }}>
        <div className="row" style={{ gap: 14 }}>
          <span>
            <span style={{ color: '#2dd4bf' }}>●</span> Pareto Rank 1
          </span>
          <span>
            <span style={{ color: '#60a5fa' }}>●</span> Industrial Baseline
          </span>
          <span>
            <span style={{ color: '#64748b' }}>●</span> Dominated
          </span>
        </div>
        <div className="mono muted" style={{ fontSize: 11.5 }}>
          {hovered
            ? `${hovered.name || hovered.id} (${hovered.highest_tier}, score=${hovered.composite_score?.toFixed(3) ?? '—'})`
            : `${pts.length} scored candidates`}
        </div>
      </div>
    </div>
  );
};
