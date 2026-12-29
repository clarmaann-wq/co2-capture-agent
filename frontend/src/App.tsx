import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Atom,
  Download,
  FlaskConical,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Square,
  Stethoscope,
} from 'lucide-react';
import {
  api,
  Campaign,
  CampaignDetailResponse,
  CampaignEvent,
  DoctorResponse,
  MoleculeRecord,
} from './api/client';
import { BudgetBar } from './components/BudgetBar';
import { HypothesisTree } from './components/HypothesisTree';
import { MoleculeViewer3D } from './components/MoleculeViewer3D';
import { ParetoChart } from './components/ParetoChart';
import { SAPTBreakdown } from './components/SAPTBreakdown';
import { SteeringPanel } from './components/SteeringPanel';

type ViewTab = 'campaigns' | 'detail' | 'benchmarks';

export default function App() {
  const [tab, setTab] = useState<ViewTab>('campaigns');
  const [campaigns, setCampaigns] = useState<Campaign[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [detail, setDetail] = useState<CampaignDetailResponse | null>(null);
  const [events, setEvents] = useState<CampaignEvent[]>([]);
  const [selectedMol, setSelectedMol] = useState<MoleculeRecord | null>(null);
  const [doctor, setDoctor] = useState<DoctorResponse | null>(null);
  const [baselines, setBaselines] = useState<Array<Record<string, unknown>>>([]);
  const [exportInfo, setExportInfo] = useState<{ bundle_dir: string; files: string[] } | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // New campaign wizard state
  const [newName, setNewName] = useState('Biogas Physical Solvent Discovery');
  const [newRegime, setNewRegime] = useState<'liquid_solvent' | 'host_guest'>('liquid_solvent');
  const [newPreset, setNewPreset] = useState('pre_combustion_biogas');
  const [newMaxIter, setNewMaxIter] = useState(8);
  const [newProposals, setNewProposals] = useState(12);
  const [newPromote, setNewPromote] = useState(3);
  const [newMaxUsd, setNewMaxUsd] = useState(10);
  const [newSeeds, setNewSeeds] = useState('');

  const refreshCampaigns = useCallback(async () => {
    try {
      const res = await api.listCampaigns();
      setCampaigns(res.campaigns);
      setErrorBanner(null);
    } catch (err) {
      setErrorBanner(`Backend API unavailable (${String(err)}). Start FastAPI with: uvicorn backend.main:app --port 8000`);
    }
  }, []);

  const refreshDetail = useCallback(async (id: string) => {
    const res = await api.getCampaign(id);
    setDetail(res);
    setSelectedMol((prev) => {
      if (prev) {
        const updated = res.molecules.find((m) => m.id === prev.id);
        if (updated) return updated;
      }
      return res.molecules[0] || null;
    });
  }, []);

  useEffect(() => {
    refreshCampaigns();
    api.doctor().then(setDoctor).catch(() => {});
    api.benchmarks().then((r) => setBaselines(r.baselines)).catch(() => {});
  }, [refreshCampaigns]);

  // Live SSE event stream & periodic detail refresh while viewing a campaign
  useEffect(() => {
    if (!activeId || tab !== 'detail') return;
    refreshDetail(activeId).catch(() => {});
    api.getEvents(activeId, 0).then((r) => setEvents(r.events)).catch(() => {});

    const es = new EventSource(`/api/campaigns/${activeId}/stream`);
    es.onmessage = (ev) => {
      try {
        const parsed = JSON.parse(ev.data) as CampaignEvent;
        setEvents((prev) => (prev.some((p) => p.id === parsed.id) ? prev : [...prev.slice(-199), parsed]));
        refreshDetail(activeId).catch(() => {});
      } catch {
        // ignore malformed keepalive
      }
    };
    const timer = window.setInterval(() => {
      refreshDetail(activeId).catch(() => {});
    }, 6000);

    return () => {
      es.close();
      window.clearInterval(timer);
    };
  }, [activeId, tab, refreshDetail]);

  const handleCreateCampaign = async (autoStart: boolean) => {
    const seedList = newSeeds
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const res = await api.createCampaign({
      name: newName,
      regime: newRegime,
      preset: newPreset,
      budgets: {
        max_iterations: Number(newMaxIter),
        proposals_per_iteration: Number(newProposals),
        tier2_promote_per_iteration: Number(newPromote),
        max_llm_usd: Number(newMaxUsd),
      },
      seed_smiles: seedList,
      auto_start: autoStart,
    });
    await refreshCampaigns();
    setActiveId(res.campaign.id);
    setTab('detail');
  };

  const openCampaign = (id: string) => {
    setActiveId(id);
    setExportInfo(null);
    setTab('detail');
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <Atom size={20} color="#2dd4bf" />
          <span>CO2 Capture Discovery Agent</span>
          <span className="brand-pill">ORCA 6 · openCOSMO-RS · Psi4 SAPT0</span>
        </div>
        <nav className="nav-tabs">
          <button className={`nav-btn ${tab === 'campaigns' ? 'active' : ''}`} onClick={() => setTab('campaigns')}>
            <FlaskConical size={15} /> Campaigns
          </button>
          <button
            className={`nav-btn ${tab === 'detail' ? 'active' : ''}`}
            disabled={!activeId}
            onClick={() => setTab('detail')}
          >
            <Activity size={15} /> Active Workstation
          </button>
          <button className={`nav-btn ${tab === 'benchmarks' ? 'active' : ''}`} onClick={() => setTab('benchmarks')}>
            <Stethoscope size={15} /> Benchmarks &amp; Physics Stack
          </button>
        </nav>
      </header>

      <main className="container stack">
        {errorBanner && (
          <div className="card" style={{ borderColor: 'var(--rose)', color: 'var(--rose)' }}>
            {errorBanner}
          </div>
        )}

        {/* ========================= CAMPAIGNS LIST & CREATOR ========================= */}
        {tab === 'campaigns' && (
          <div className="grid-main">
            <div className="card">
              <div className="card-title">
                <span>Discovery Campaigns</span>
                <button className="btn btn-sm" onClick={refreshCampaigns}>
                  <RefreshCw size={12} /> Refresh
                </button>
              </div>
              {campaigns.length === 0 ? (
                <div className="muted" style={{ padding: '24px 0' }}>
                  No campaigns yet. Configure your capture regime and operating gas stream on the right to launch one.
                </div>
              ) : (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Campaign</th>
                      <th>Regime</th>
                      <th>Status</th>
                      <th>Iter</th>
                      <th>Tier 2A</th>
                      <th>Best HV</th>
                      <th>LLM $</th>
                    </tr>
                  </thead>
                  <tbody>
                    {campaigns.map((c) => (
                      <tr key={c.id} onClick={() => openCampaign(c.id)}>
                        <td>
                          <strong>{c.name}</strong>
                          <div className="mono muted" style={{ fontSize: 11 }}>
                            {c.id} · {c.operating_conditions.preset_name}
                          </div>
                        </td>
                        <td className="mono">{c.regime}</td>
                        <td>
                          <span className={`badge badge-${c.status}`}>{c.status}</span>
                        </td>
                        <td className="mono">{c.current_iteration}</td>
                        <td className="mono">{c.total_tier2_jobs}</td>
                        <td className="mono" style={{ color: 'var(--accent)' }}>
                          {c.best_hypervolume.toFixed(4)}
                        </td>
                        <td className="mono">${c.total_llm_usd.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>

            <div className="card stack">
              <div className="card-title">
                <span>New Autonomous Discovery Campaign</span>
                <Plus size={14} />
              </div>

              <div>
                <label className="field-label">Campaign Name</label>
                <input className="input" value={newName} onChange={(e) => setNewName(e.target.value)} />
              </div>

              <div className="grid-2">
                <div>
                  <label className="field-label">Capture Regime</label>
                  <select className="select" value={newRegime} onChange={(e) => setNewRegime(e.target.value as 'liquid_solvent' | 'host_guest')}>
                    <option value="liquid_solvent">Liquid Physical Solvents (COSMO-RS + MD)</option>
                    <option value="host_guest">Host–Guest Binding (DFT BSSE + SAPT0)</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">Gas Stream Preset</label>
                  <select className="select" value={newPreset} onChange={(e) => setNewPreset(e.target.value)}>
                    <option value="pre_combustion_biogas">Pre-Combustion / Biogas (20 bar, CO2/CH4/H2O)</option>
                    <option value="pre_combustion_syngas">Syngas (30 bar, CO2/H2/N2)</option>
                    <option value="post_combustion_flue">Post-Combustion Flue (1 bar, 313 K, CO2/N2/H2O)</option>
                  </select>
                </div>
              </div>

              <div className="grid-2">
                <div>
                  <label className="field-label">Max Iterations</label>
                  <input className="input mono" type="number" value={newMaxIter} onChange={(e) => setNewMaxIter(Number(e.target.value))} />
                </div>
                <div>
                  <label className="field-label">Proposals / Iter</label>
                  <input className="input mono" type="number" value={newProposals} onChange={(e) => setNewProposals(Number(e.target.value))} />
                </div>
                <div>
                  <label className="field-label">Tier 2A Promotions / Iter</label>
                  <input className="input mono" type="number" value={newPromote} onChange={(e) => setNewPromote(Number(e.target.value))} />
                </div>
                <div>
                  <label className="field-label">Max LLM Spend (USD)</label>
                  <input className="input mono" type="number" value={newMaxUsd} onChange={(e) => setNewMaxUsd(Number(e.target.value))} />
                </div>
              </div>

              <div>
                <label className="field-label">Optional Seed SMILES (added alongside Industrial Baselines)</label>
                <input
                  className="input mono"
                  placeholder="COCCOC(=O)OC, O=S1(=O)CCC(C)C1"
                  value={newSeeds}
                  onChange={(e) => setNewSeeds(e.target.value)}
                />
              </div>

              <div className="row" style={{ justifyContent: 'flex-end' }}>
                <button className="btn" onClick={() => handleCreateCampaign(false)}>
                  Create Paused
                </button>
                <button className="btn btn-primary" onClick={() => handleCreateCampaign(true)}>
                  <Play size={13} /> Launch Campaign
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ========================= ACTIVE CAMPAIGN WORKSTATION ========================= */}
        {tab === 'detail' && detail && (
          <div className="stack">
            <div className="space-between">
              <div>
                <div className="row">
                  <h2 style={{ margin: 0, fontSize: 19 }}>{detail.campaign.name}</h2>
                  <span className={`badge badge-${detail.campaign.status}`}>{detail.campaign.status}</span>
                  <span className="badge">{detail.campaign.regime}</span>
                </div>
                <div className="mono muted" style={{ fontSize: 12, marginTop: 3 }}>
                  {detail.campaign.id} · T_abs={detail.campaign.operating_conditions.temperature_abs_k} K · P_abs=
                  {detail.campaign.operating_conditions.pressure_abs_bar} bar · Swing={detail.campaign.operating_conditions.swing_mode} ·
                  LLM={detail.campaign.llm_config.provider}/{detail.campaign.llm_config.model}
                </div>
              </div>

              <div className="row">
                <button
                  className="btn btn-primary"
                  disabled={detail.campaign.is_active}
                  onClick={async () => {
                    await api.startCampaign(detail.campaign.id);
                    refreshDetail(detail.campaign.id);
                  }}
                >
                  <Play size={13} /> {detail.campaign.current_iteration > 0 ? 'Resume' : 'Start'}
                </button>
                <button
                  className="btn"
                  disabled={!detail.campaign.is_active}
                  onClick={async () => {
                    await api.pauseCampaign(detail.campaign.id);
                    refreshDetail(detail.campaign.id);
                  }}
                >
                  <Pause size={13} /> Pause
                </button>
                <button
                  className="btn btn-danger"
                  onClick={async () => {
                    await api.stopCampaign(detail.campaign.id);
                    refreshDetail(detail.campaign.id);
                  }}
                >
                  <Square size={13} /> Stop
                </button>
                <button
                  className="btn"
                  onClick={async () => {
                    const res = await api.exportCampaign(detail.campaign.id);
                    setExportInfo({ bundle_dir: res.bundle_dir, files: res.files });
                  }}
                >
                  <Download size={13} /> Export Bundle
                </button>
              </div>
            </div>

            {exportInfo && (
              <div className="card" style={{ borderColor: 'var(--emerald)', fontSize: 12.5 }}>
                <strong style={{ color: 'var(--emerald)' }}>Publication bundle exported:</strong>{' '}
                <span className="mono">{exportInfo.bundle_dir}</span> ({exportInfo.files.join(', ')})
              </div>
            )}

            <BudgetBar campaign={detail.campaign} />

            <div className="grid-main">
              <div className="stack">
                <ParetoChart
                  molecules={detail.molecules}
                  regime={detail.campaign.regime}
                  selectedId={selectedMol?.id ?? null}
                  onSelect={setSelectedMol}
                />

                {/* Candidate & Baseline Leaderboard Table */}
                <div className="card" style={{ overflowX: 'auto' }}>
                  <div className="card-title">
                    <span>Candidates &amp; Industrial Baselines ({detail.molecules.length})</span>
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Rank</th>
                        <th>Molecule</th>
                        <th>Tier</th>
                        <th>Status</th>
                        <th>Score</th>
                        <th>DeltaH (kJ/mol)</th>
                        <th>H_CO2 / Sel</th>
                        <th>SA</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.molecules.map((m) => {
                        const t0 = m.properties?.tier0 || {};
                        const t1 = m.properties?.tier1 || {};
                        const t2 = m.properties?.tier2a || {};
                        const dh =
                          (t2.delta_h_abs_kj_mol as number | undefined) ??
                          (t2.delta_e_co2_bsse_kj_mol as number | undefined) ??
                          (t1.delta_e_co2_xtb_kj_mol as number | undefined);
                        const hCo2 = t2.h_co2_abs_bar as number | undefined;
                        const sel =
                          (t2.primary_selectivity as number | undefined) ??
                          (t2.selectivity_delta_e_dft_kj_mol as number | undefined) ??
                          (t1.selectivity_delta_e_xtb_kj_mol as number | undefined);
                        return (
                          <tr
                            key={m.id}
                            className={selectedMol?.id === m.id ? 'selected-row' : ''}
                            onClick={() => setSelectedMol(m)}
                          >
                            <td className="mono">{m.pareto_rank ?? '—'}</td>
                            <td>
                              <div className="row" style={{ gap: 6 }}>
                                <strong>{m.name || m.id}</strong>
                                {m.is_baseline && <span className="badge badge-baseline">baseline</span>}
                              </div>
                              <div className="mono muted" style={{ fontSize: 11 }}>
                                {m.canonical_smiles}
                              </div>
                            </td>
                            <td className="mono">{m.highest_tier}</td>
                            <td>
                              <span className={`badge badge-${m.status}`}>{m.status}</span>
                            </td>
                            <td className="mono" style={{ color: 'var(--accent)' }}>
                              {m.composite_score?.toFixed(3) ?? '—'}
                            </td>
                            <td className="mono">{dh !== undefined ? dh.toFixed(1) : '—'}</td>
                            <td className="mono">
                              {hCo2 !== undefined ? `${hCo2.toFixed(1)} bar` : '—'} / {sel !== undefined ? sel.toFixed(1) : '—'}
                            </td>
                            <td className="mono">{typeof t0.sa_score === 'number' ? t0.sa_score.toFixed(2) : '—'}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <SteeringPanel
                  campaign={detail.campaign}
                  selectedMolecule={selectedMol}
                  onSteered={() => refreshDetail(detail.campaign.id)}
                />
              </div>

              <div className="stack">
                <MoleculeViewer3D campaignId={detail.campaign.id} molecule={selectedMol} />
                <SAPTBreakdown molecule={selectedMol} />
                <HypothesisTree hypotheses={detail.hypotheses} />

                {/* Live SSE Event Log */}
                <div className="card">
                  <div className="card-title">
                    <span>Live Discovery Stream</span>
                    <span className="badge">{events.length} events</span>
                  </div>
                  <div className="log-feed">
                    {events.length === 0 ? (
                      <div className="muted">Waiting for campaign events...</div>
                    ) : (
                      [...events].reverse().map((ev) => (
                        <div key={ev.id} className="log-line">
                          <span className="muted">{ev.created_at.slice(11, 19)}</span>
                          <span style={{ color: ev.level === 'error' ? 'var(--rose)' : 'var(--accent)' }}>[{ev.event_type}]</span>
                          <span>{ev.message}</span>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ========================= BENCHMARKS & PHYSICS DOCTOR ========================= */}
        {tab === 'benchmarks' && (
          <div className="grid-main">
            <div className="card">
              <div className="card-title">
                <span>Industrial Physical CO2 Capture Baselines (Literature Reference)</span>
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Baseline</th>
                    <th>SMILES</th>
                    <th>Exp H_CO2 (298 K)</th>
                    <th>Exp DeltaH_abs</th>
                    <th>Tb / Tm (K)</th>
                    <th>P_vap (Pa)</th>
                  </tr>
                </thead>
                <tbody>
                  {baselines.map((b, i) => {
                    const exp = (b.experimental as Record<string, unknown>) || {};
                    return (
                      <tr key={i}>
                        <td>
                          <strong>{String(b.name)}</strong>
                          <div className="muted" style={{ fontSize: 11 }}>
                            {String(exp.reference || '')}
                          </div>
                        </td>
                        <td className="mono">{String(b.smiles)}</td>
                        <td className="mono">{String(exp.h_co2_298k_bar ?? '—')} bar</td>
                        <td className="mono">{String(exp.delta_h_abs_kj_mol ?? '—')} kJ/mol</td>
                        <td className="mono">
                          {String(exp.tb_k ?? '—')} / {String(exp.tm_k ?? '—')}
                        </td>
                        <td className="mono">{String(exp.pvap_298k_pa ?? '—')}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="card stack">
              <div className="card-title">
                <span>Local Physics Engine Readiness (WSL2 / Conda / ORCA 6)</span>
              </div>
              {!doctor ? (
                <div className="muted">Loading stack diagnostics...</div>
              ) : (
                <>
                  <div className="mono muted" style={{ fontSize: 12 }}>
                    {doctor.physics_stack.platform} · Python {doctor.physics_stack.python} ·{' '}
                    {doctor.physics_stack.cpu_cores_configured} CPU cores · Cache entries: {doctor.cache.total_entries}
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Engine</th>
                        <th>Status</th>
                        <th>Version / Path</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(doctor.physics_stack.engines).map(([name, info]) => (
                        <tr key={name}>
                          <td className="mono">{name}</td>
                          <td>
                            <span className={`badge ${info.available ? 'badge-ready' : 'badge-failed'}`}>
                              {info.available ? 'READY' : 'MISSING'}
                            </span>
                          </td>
                          <td className="mono muted" style={{ fontSize: 11 }}>
                            {info.version || info.path || 'Install via scripts/setup_wsl_env.sh'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
