import React from 'react';
import { Hypothesis } from '../api/client';

interface Props {
  hypotheses: Hypothesis[];
}

export const HypothesisTree: React.FC<Props> = ({ hypotheses }) => {
  return (
    <div className="card">
      <div className="card-title">
        <span>Scientific Hypothesis Lineage</span>
        <span className="badge">{hypotheses.length} hypotheses</span>
      </div>
      {hypotheses.length === 0 ? (
        <div className="muted" style={{ fontSize: 12.5 }}>
          No hypotheses generated yet. Start the campaign to run Iteration 0 baselines and Iteration 1 LLM proposals.
        </div>
      ) : (
        <div className="stack" style={{ maxHeight: 340, overflowY: 'auto', paddingRight: 4 }}>
          {hypotheses.map((h) => (
            <div
              key={h.id}
              style={{
                padding: '10px 12px',
                borderRadius: 8,
                background: 'var(--bg)',
                border: '1px solid var(--border)',
              }}
            >
              <div className="space-between" style={{ marginBottom: 4 }}>
                <strong style={{ fontSize: 13 }}>{h.title}</strong>
                <span className={`badge badge-${h.status}`}>{h.status}</span>
              </div>
              <div className="muted" style={{ fontSize: 12 }}>
                {h.rationale}
              </div>
              {h.chemical_strategy && (
                <div style={{ fontSize: 11.5, marginTop: 5, color: 'var(--accent)' }}>
                  Strategy: {h.chemical_strategy}
                </div>
              )}
              {h.outcome_notes && (
                <div style={{ fontSize: 11.5, marginTop: 4, color: 'var(--emerald)' }}>
                  Outcome: {h.outcome_notes}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
