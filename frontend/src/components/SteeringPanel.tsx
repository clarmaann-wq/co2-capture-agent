import React, { useState } from 'react';
import { Send, Sliders, PlusCircle, ShieldAlert } from 'lucide-react';
import { api, Campaign, MoleculeRecord } from '../api/client';

interface Props {
  campaign: Campaign;
  selectedMolecule: MoleculeRecord | null;
  onSteered: () => void;
}

export const SteeringPanel: React.FC<Props> = ({ campaign, selectedMolecule, onSteered }) => {
  const [guidance, setGuidance] = useState('');
  const [injectSmiles, setInjectSmiles] = useState('');
  const [blacklistSmarts, setBlacklistSmarts] = useState('');
  const [tempAbs, setTempAbs] = useState(String(campaign.operating_conditions.temperature_abs_k));
  const [pressAbs, setPressAbs] = useState(String(campaign.operating_conditions.pressure_abs_bar));
  const [dhMin, setDhMin] = useState(String((campaign.guardrails?.sweet_spot as Record<string, number> | undefined)?.delta_h_min_kj_mol ?? -38));
  const [dhMax, setDhMax] = useState(String((campaign.guardrails?.sweet_spot as Record<string, number> | undefined)?.delta_h_max_kj_mol ?? -14));
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const sendSteer = async (eventType: string, payload: Record<string, unknown>, label: string) => {
    try {
      await api.steerCampaign(campaign.id, eventType, payload);
      setStatusMsg(`Queued: ${label}`);
      onSteered();
    } catch (err) {
      setStatusMsg(`Error: ${String(err)}`);
    }
  };

  return (
    <div className="card stack">
      <div className="card-title">
        <span>Mid-Run Human Steering</span>
        <Sliders size={14} />
      </div>

      {/* Natural-language chemical guidance */}
      <div>
        <label className="field-label">Chemical Hypothesis / Guidance for Next Iteration</label>
        <div className="row">
          <input
            className="input"
            placeholder="e.g. Explore cyclic sulfones & lightly fluorinated carbonates; avoid hydrolysable esters"
            value={guidance}
            onChange={(e) => setGuidance(e.target.value)}
          />
          <button
            className="btn btn-primary"
            disabled={!guidance.trim()}
            onClick={async () => {
              await sendSteer('guidance', { text: guidance.trim() }, 'chemical guidance');
              setGuidance('');
            }}
          >
            <Send size={13} /> Send
          </button>
        </div>
      </div>

      {/* Inject custom SMILES & SMARTS blacklist */}
      <div className="grid-2">
        <div>
          <label className="field-label">Inject Custom SMILES (comma-separated)</label>
          <div className="row">
            <input
              className="input mono"
              placeholder="O=S1(=O)CCC(F)C1, COCCOC(=O)OC"
              value={injectSmiles}
              onChange={(e) => setInjectSmiles(e.target.value)}
            />
            <button
              className="btn"
              disabled={!injectSmiles.trim()}
              onClick={async () => {
                const mols = injectSmiles
                  .split(',')
                  .map((s) => s.trim())
                  .filter(Boolean);
                await sendSteer('inject_smiles', { molecules: mols }, `inject ${mols.length} SMILES`);
                setInjectSmiles('');
              }}
            >
              <PlusCircle size={13} /> Inject
            </button>
          </div>
        </div>

        <div>
          <label className="field-label">Blacklist Functional Group (SMARTS)</label>
          <div className="row">
            <input
              className="input mono"
              placeholder="C(=O)O[#6]"
              value={blacklistSmarts}
              onChange={(e) => setBlacklistSmarts(e.target.value)}
            />
            <button
              className="btn btn-danger"
              disabled={!blacklistSmarts.trim()}
              onClick={async () => {
                await sendSteer('blacklist_smarts', { smarts: [blacklistSmarts.trim()] }, 'SMARTS blacklist');
                setBlacklistSmarts('');
              }}
            >
              <ShieldAlert size={13} /> Ban
            </button>
          </div>
        </div>
      </div>

      {/* Dynamic T, P & Delta H sweet-spot editor */}
      <div className="grid-2">
        <div className="row">
          <div style={{ flex: 1 }}>
            <label className="field-label">T_abs (K)</label>
            <input className="input mono" value={tempAbs} onChange={(e) => setTempAbs(e.target.value)} />
          </div>
          <div style={{ flex: 1 }}>
            <label className="field-label">P_abs (bar)</label>
            <input className="input mono" value={pressAbs} onChange={(e) => setPressAbs(e.target.value)} />
          </div>
          <button
            className="btn"
            style={{ marginTop: 18 }}
            onClick={() =>
              sendSteer(
                'update_conditions',
                { temperature_abs_k: Number(tempAbs), pressure_abs_bar: Number(pressAbs) },
                'T/P update',
              )
            }
          >
            Update T/P
          </button>
        </div>

        <div className="row">
          <div style={{ flex: 1 }}>
            <label className="field-label">DeltaH min (kJ/mol)</label>
            <input className="input mono" value={dhMin} onChange={(e) => setDhMin(e.target.value)} />
          </div>
          <div style={{ flex: 1 }}>
            <label className="field-label">DeltaH max (kJ/mol)</label>
            <input className="input mono" value={dhMax} onChange={(e) => setDhMax(e.target.value)} />
          </div>
          <button
            className="btn"
            style={{ marginTop: 18 }}
            onClick={() =>
              sendSteer(
                'update_guardrails',
                { sweet_spot: { delta_h_min_kj_mol: Number(dhMin), delta_h_max_kj_mol: Number(dhMax) } },
                'sweet-spot update',
              )
            }
          >
            Set Window
          </button>
        </div>
      </div>

      {/* Manual promotion buttons for selected candidate */}
      {selectedMolecule && (
        <div className="space-between" style={{ paddingTop: 6, borderTop: '1px solid var(--border)' }}>
          <span style={{ fontSize: 12 }}>
            Selected: <strong className="mono">{selectedMolecule.name || selectedMolecule.id}</strong> ({selectedMolecule.highest_tier})
          </span>
          <div className="row">
            <button
              className="btn btn-sm"
              onClick={() =>
                sendSteer('promote_tier2a', { molecule_id: selectedMolecule.id }, `Tier 2A DFT for ${selectedMolecule.name || selectedMolecule.id}`)
              }
            >
              Promote → Tier 2A (ORCA/COSMO/SAPT0)
            </button>
            <button
              className="btn btn-sm"
              onClick={() =>
                sendSteer('promote_tier2b', { molecule_id: selectedMolecule.id }, `Tier 2B OpenMM MD for ${selectedMolecule.name || selectedMolecule.id}`)
              }
            >
              Promote → Tier 2B (OpenMM MD)
            </button>
          </div>
        </div>
      )}

      {statusMsg && (
        <div className="mono" style={{ fontSize: 11.5, color: 'var(--accent)' }}>
          {statusMsg}
        </div>
      )}
    </div>
  );
};
