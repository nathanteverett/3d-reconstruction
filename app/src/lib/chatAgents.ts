export type Harness = 'codex' | 'claude';

export interface ChatAgent {
  id: string;
  name: string;
  harness: Harness;
  instructions: string;
  model: string;
  effort: string;
}

export interface ChatModel {
  id: string;
  label: string;
  efforts: string[];
  defaultEffort: string;
}

export const initialAgents: ChatAgent[] = [
  { id: 'codex', name: 'Codex', harness: 'codex', instructions: '', model: '', effort: '' },
  { id: 'claude', name: 'Claude Code', harness: 'claude', instructions: '', model: '', effort: '' },
];

export const claudeModels: ChatModel[] = ['sonnet', 'opus', 'haiku', 'fable'].map((id) => ({
  id, label: id[0].toUpperCase() + id.slice(1),
  efforts: ['low', 'medium', 'high', 'xhigh', 'max'], defaultEffort: 'medium',
}));

export function isChatAgent(value: unknown): value is ChatAgent {
  if (!value || typeof value !== 'object') return false;
  const a = value as Partial<ChatAgent>;
  return typeof a.id === 'string' && !!a.id && typeof a.name === 'string' && !!a.name.trim()
    && (a.harness === 'claude' || a.harness === 'codex')
    && typeof a.instructions === 'string' && typeof a.model === 'string' && typeof a.effort === 'string';
}

export function resolveOptions(agent: ChatAgent, catalog: ChatModel[]) {
  const model = catalog.find((item) => item.id === agent.model) ?? catalog[0];
  // A saved choice still works when the offline catalog is unavailable.
  if (!model) return { model: agent.model, effort: agent.effort };
  return { model: model.id, effort: model.efforts.includes(agent.effort) ? agent.effort : model.defaultEffort };
}
