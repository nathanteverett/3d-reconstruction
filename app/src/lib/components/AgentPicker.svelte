<script lang="ts">
  import { onMount, tick, untrack } from 'svelte';
  import { api } from '$lib/api';
  import { claudeModels, initialAgents, isChatAgent, resolveOptions, type ChatAgent, type ChatModel, type Harness } from '$lib/chatAgents';

  let { disabled, onselect }: { disabled: boolean; onselect: (agent: ChatAgent) => void } = $props();
  const storageKey = 'motion-study.chat-agents.v1';
  let agents = $state<ChatAgent[]>(initialAgents);
  let selected = $state('codex');
  let codexModels = $state<ChatModel[]>([]);
  let adding = $state(false);
  let name = $state('');
  let harness = $state<Harness>('codex');
  let instructions = $state('');
  let error = $state('');
  let nameInput = $state<HTMLInputElement>();
  let agent = $derived(agents.find((a) => a.id === selected) ?? agents[0]);
  let models = $derived(agent.harness === 'codex' ? codexModels : claudeModels);
  let options = $derived(resolveOptions(agent, models));
  let efforts = $derived(models.find((m) => m.id === options.model)?.efforts ?? []);

  onMount(() => {
    try {
      const raw = localStorage.getItem(storageKey);
      if (raw) {
        const saved = JSON.parse(raw);
        if (Array.isArray(saved.agents) && saved.agents.length && saved.agents.every(isChatAgent)) {
          agents = saved.agents;
          selected = agents.find((a) => a.id === saved.selected)?.id ?? agents[0].id;
        }
      }
    } catch { error = 'Saved agent settings could not be loaded.'; }
    void api.codexChatModels().then((models) => { codexModels = models; }).catch(() => {});
  });

  $effect(() => {
    const next = { ...agent, ...options };
    untrack(() => onselect(next));
  });

  function persist() {
    try {
      localStorage.setItem(storageKey, JSON.stringify({ selected, agents }));
      error = '';
    } catch { error = 'These settings will last for this window only. Local storage is unavailable.'; }
  }

  function changeOptions(update: Partial<Pick<ChatAgent, 'model' | 'effort'>>) {
    agents = agents.map((a) => a.id === selected ? { ...a, ...update } : a);
    persist();
  }

  async function openForm() {
    harness = agent.harness;
    name = instructions = error = '';
    adding = true;
    await tick();
    nameInput?.focus();
  }

  function addAgent() {
    const label = name.trim();
    if (!label) { error = 'Enter an agent name.'; return; }
    if (agents.some((a) => a.name.toLowerCase() === label.toLowerCase())) {
      error = 'An agent with that name already exists.';
      return;
    }
    const added = { id: 'profile-' + label.toLowerCase(), name: label, harness, instructions: instructions.trim(),
      model: '', effort: '' };
    agents = [...agents, added];
    selected = added.id;
    adding = false;
    persist();
  }
</script>

<div class="picker">
  <div class="agent-row">
    <label>Agent
      <select value={selected} disabled={disabled || adding}
        onchange={(e) => { selected = e.currentTarget.value; persist(); }}>
        {#each agents as a (a.id)}<option value={a.id}>{a.name}</option>{/each}
      </select>
    </label>
    <button type="button" disabled={disabled || adding} onclick={openForm}>Add agent</button>
  </div>
  {#if adding}
    <form onsubmit={(e) => { e.preventDefault(); addAgent(); }}>
      <label>Name<input bind:this={nameInput} type="text" bind:value={name} maxlength="60" required /></label>
      <label>Harness<select bind:value={harness}><option value="codex">Codex CLI</option><option value="claude">Claude Code</option></select></label>
      <label>Instructions (optional)<textarea rows="2" bind:value={instructions} placeholder="How should this agent answer?"></textarea></label>
      <div class="buttons">
        <button class="primary" disabled={disabled || !name.trim()}>Save agent</button>
        <button type="button" onclick={() => { adding = false; error = ''; }}>Cancel</button>
      </div>
    </form>
  {:else}
    <div class="models">
      <label>Model
        {#if models.length}
          <select disabled={disabled} value={options.model} onchange={(e) => changeOptions({ model: e.currentTarget.value, effort: '' })}>
            {#each models as m (m.id)}<option value={m.id}>{m.label}</option>{/each}
          </select>
        {:else}
          <input type="text" disabled={disabled} value={agent.model} placeholder="CLI default" onchange={(e) => changeOptions({ model: e.currentTarget.value.trim() })}/>
        {/if}
      </label>
      <label>Effort<select disabled={disabled} value={options.effort} onchange={(e) => changeOptions({ effort: e.currentTarget.value })}>
        {#if !efforts.length}<option value="">Default</option>{/if}
        {#each efforts.length ? efforts : ['low','medium','high','xhigh'] as level}
          <option value={level}>{level}</option>
        {/each}
      </select></label>
    </div>
  {/if}
  {#if error}<p role="alert">{error}</p>{/if}
</div>

<style>
  .picker { padding: 0.7rem 1rem; border-bottom: 1px solid var(--rule); display: grid; gap: 0.5rem; max-height: 45vh; overflow: auto; }
  .agent-row, .models { display: grid; grid-template-columns: minmax(0,1fr) auto; gap: 0.5rem; align-items: end; }
  .models { grid-template-columns: minmax(0,1.6fr) minmax(0,1fr); }
  label { display: grid; gap: 0.15rem; font-size: var(--step--1); color: var(--silver); min-width: 0; }
  button, select, input { font-size: var(--step--1); }
  select, input { min-width: 0; }
  form { display: grid; gap: 0.4rem; }
  textarea { resize: vertical; font: inherit; color: var(--white); background: var(--plate); border: 1px solid var(--rule-strong); border-radius: 6px; padding: 0.5rem; }
  .buttons { display: flex; gap: 0.5rem; }
  p { margin: 0; color: var(--alert); font-size: var(--step--1); }
</style>
