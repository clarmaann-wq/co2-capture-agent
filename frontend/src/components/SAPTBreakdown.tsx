import React from 'react';
import { MoleculeRecord } from '../api/client';

interface Props {
  molecule: MoleculeRecord | null;
}

export const SAPTBreakdown: React.FC<Props> = ({ molecule }) => {
  const sapt = molecule?.properties?.tier2a?.sapt0;

  if (!molecule || !sapt || !sapt.converged) {
    return (
      <div className="card">
        <div className="card-title">
          <span>Psi4 SAPT0 Energy Decomposition</span>
        </div>
        <div className="muted" style={{ fontSize: 12.5 }}>
          {molecule
            ? 'SAPT0 energy decomposition appears after Tier 2A (ORCA + Psi4) completes for this candidate.'
            : 'Select a Tier 2A molecule to inspect Electrostatics, Dispersion, Induction, and Exchange contributions.'}
        </div>
      </div>
    );
  }

  const terms = [
    { label: 'Electrostatics', value: sapt.elst_kj_mol ?? 0, color: '#60a5fa' },
    { label: 'Dispersion', value: sapt.disp_kj_mol ?? 0, color: '#2dd4bf' },
    { label: 'Induction', value: sapt.ind_kj_mol ?? 0, color: '#a78bfa' },
    { label: 'Exchange (rep.)', value: sapt.exch_kj_mol ?? 0, color: '#fb7185' },
    { label: 'Total SAPT0', value: sapt.total_kj_mol ?? 0, color: '#f59e0b' },
  ];
  const maxAbs = Math.max(10, ...terms.map((t) => Math.abs(t.value)));

  return (
    <div className="card">
      <div className="card-title">
        <span>Psi4 SAPT0 Energy Decomposition</span>
        <span className="badge">{sapt.method || 'sapt0/jun-cc-pVDZ'}</span>
      </div>
      <div className="stack" style={{ gap: 9 }}>
        {terms.map((t) => {
          const pct = Math.min(100, (Math.abs(t.value) / maxAbs) * 100);
          return (
            <div key={t.label}>
              <div className="space-between" style={{ fontSize: 12, marginBottom: 3 }}>
                <span>{t.label}</span>
                <span className="mono" style={{ color: t.color, fontWeight: 600 }}>
                  {t.value >= 0 ? `+${t.value.toFixed(2)}` : t.value.toFixed(2)} kJ/mol
                </span>
              </div>
              <div style={{ height: 7, background: 'var(--bg)', borderRadius: 999, overflow: 'hidden', border: '1px solid var(--border)' }}>
                <div style={{ width: `${pct}%`, height: '100%', background: t.color }} />
              </div>
            </div>
          );
        })}
      </div>
      {sapt.electrostatic_fraction !== undefined && sapt.dispersion_fraction !== undefined && (
        <div className="muted mono" style={{ marginTop: 10, fontSize: 11.5 }}>
          Attractive split: Elst {(sapt.electrostatic_fraction * 100).toFixed(0)}% · Disp{' '}
          {(sapt.dispersion_fraction * 100).toFixed(0)}% · Ind {((sapt.induction_fraction ?? 0) * 100).toFixed(0)}%
        </div>
      )}
    </div>
  );
};
