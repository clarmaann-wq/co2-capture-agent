export interface OperatingConditions {
  preset_name: string;
  temperature_abs_k: number;
  pressure_abs_bar: number;
  temperature_des_k: number;
  pressure_des_bar: number;
  swing_mode: 'PSA' | 'TSA' | 'PTSA';
  gas_mole_fractions: Record<string, number>;
  primary_competitor: string;
}

export interface BudgetConfig {
  max_iterations: number;
  proposals_per_iteration: number;
  tier2_promote_per_iteration: number;
  max_wall_clock_hours: number;
  max_tier2_jobs: number;
  max_llm_usd: number;
  hypervolume_plateau_iters: number;
  run_tier2b_on_champions: boolean;
}

export interface Campaign {
  id: string;
  name: string;
  regime: 'liquid_solvent' | 'host_guest';
  status: string;
  description: string;
  operating_conditions: OperatingConditions;
  guardrails: Record<string, unknown>;
  budgets: BudgetConfig;
  method_config: Record<string, unknown>;
  llm_config: { provider: string; model: string };
  current_iteration: number;
  total_tier2_jobs: number;
  total_llm_usd: number;
  best_hypervolume: number;
  plateau_counter: number;
  stop_reason: string | null;
  is_active?: boolean;
  created_at: string;
  updated_at: string;
}

export interface Hypothesis {
  id: string;
  campaign_id: string;
  iteration_id: number | null;
  parent_hypothesis_id: string | null;
  title: string;
  rationale: string;
  chemical_strategy: string;
  status: string;
  outcome_notes: string;
  created_at: string;
}

export interface SAPT0Data {
  converged: boolean;
  method?: string;
  elst_kj_mol?: number;
  exch_kj_mol?: number;
  ind_kj_mol?: number;
  disp_kj_mol?: number;
  total_kj_mol?: number;
  electrostatic_fraction?: number;
  dispersion_fraction?: number;
  induction_fraction?: number;
}

export interface MoleculeRecord {
  id: string;
  campaign_id: string;
  iteration_id: number | null;
  hypothesis_id: string | null;
  smiles: string;
  canonical_smiles: string;
  inchikey: string;
  name: string;
  source: string;
  is_baseline: boolean;
  highest_tier: string;
  status: string;
  pareto_rank: number | null;
  pareto_dominated: boolean;
  composite_score: number | null;
  acquisition_score: number | null;
  failure_reason: string | null;
  properties: {
    tier0?: Record<string, unknown>;
    tier1?: Record<string, unknown>;
    tier2a?: Record<string, unknown> & { sapt0?: SAPT0Data };
    tier2b?: Record<string, unknown>;
    objectives?: Record<string, number>;
    experimental?: Record<string, unknown>;
  };
}

export interface CampaignEvent {
  id: number;
  campaign_id: string;
  event_type: string;
  level: string;
  message: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface CampaignDetailResponse {
  campaign: Campaign;
  iterations: Array<Record<string, unknown>>;
  hypotheses: Hypothesis[];
  molecules: MoleculeRecord[];
  steering_events: Array<Record<string, unknown>>;
}

export interface DoctorResponse {
  physics_stack: {
    platform: string;
    python: string;
    cpu_cores_configured: number;
    engines: Record<string, { available: boolean; version?: string | null; path?: string | null }>;
    tier_readiness: Record<string, boolean>;
  };
  cache: { total_entries: number; by_engine: Array<{ tier: string; engine: string; count: number }> };
  regimes: Record<string, string>;
  presets: Record<string, OperatingConditions>;
  default_llm: { provider: string; model: string };
}

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${body}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  doctor: () => jsonFetch<DoctorResponse>('/api/doctor'),
  benchmarks: () => jsonFetch<{ baselines: Array<Record<string, unknown>> }>('/api/benchmarks'),
  listCampaigns: () => jsonFetch<{ campaigns: Campaign[] }>('/api/campaigns'),
  createCampaign: (body: Record<string, unknown>) =>
    jsonFetch<{ campaign: Campaign }>('/api/campaigns', { method: 'POST', body: JSON.stringify(body) }),
  getCampaign: (id: string) => jsonFetch<CampaignDetailResponse>(`/api/campaigns/${id}`),
  startCampaign: (id: string) => jsonFetch(`/api/campaigns/${id}/start`, { method: 'POST' }),
  pauseCampaign: (id: string) => jsonFetch(`/api/campaigns/${id}/pause`, { method: 'POST' }),
  stopCampaign: (id: string) => jsonFetch(`/api/campaigns/${id}/stop`, { method: 'POST' }),
  steerCampaign: (id: string, event_type: string, payload: Record<string, unknown>) =>
    jsonFetch(`/api/campaigns/${id}/steer`, {
      method: 'POST',
      body: JSON.stringify({ event_type, payload }),
    }),
  getEvents: (id: string, afterId = 0) =>
    jsonFetch<{ events: CampaignEvent[] }>(`/api/campaigns/${id}/events?after_id=${afterId}`),
  getMoleculeXYZ: async (campaignId: string, molId: string): Promise<string> => {
    const res = await fetch(`/api/campaigns/${campaignId}/molecules/${molId}/xyz`);
    if (!res.ok) throw new Error('Failed to fetch XYZ geometry');
    return res.text();
  },
  exportCampaign: (id: string) =>
    jsonFetch<{ bundle_dir: string; files: string[]; report_markdown: string }>(`/api/campaigns/${id}/export`, {
      method: 'POST',
    }),
};
