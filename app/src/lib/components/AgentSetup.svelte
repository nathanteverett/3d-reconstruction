<script lang="ts">
  import { onMount } from 'svelte';
  import { api, type AgentSetup } from '$lib/api';

  type Client = 'claude-desktop' | 'cursor' | 'codex' | 'claude_code' | 'other';
  let client = $state<Client>('claude-desktop');
  let setup = $state<AgentSetup | null>(null);
  let busy = $state(false);
  let message = $state('');
  let error = $state('');
  let manual = $state(false);
  const desktop = $derived(client === 'claude-desktop' || client === 'cursor');
  const name = $derived(client === 'cursor' ? 'Cursor' : 'Claude Desktop');
  const command = $derived(client === 'codex' || client === 'claude_code');
  const text = $derived(!setup ? '' : client === 'codex' || client === 'claude_code'
    ? setup[client] : JSON.stringify(setup.json, null, 2));

  onMount(load);

  async function load() {
    error = '';
    try {
      setup = await api.agentSetup();
    } catch (e) {
      error = String(e);
    }
  }

  function reset() {
    manual = false;
    message = '';
    error = '';
  }

  async function install() {
    if (client !== 'claude-desktop' && client !== 'cursor') return;
    busy = true;
    message = '';
    error = '';
    try {
      await api.openAgentInstaller(client);
      message = `Finish installing Motion Study in ${name}.`;
    } catch (e) {
      error = String(e);
      manual = true;
    } finally {
      busy = false;
    }
  }

  async function copy() {
    busy = true;
    error = '';
    message = '';
    try {
      await navigator.clipboard.writeText(text);
      message = command ? 'Command copied.' : 'Configuration copied.';
    } catch {
      error = 'Select the text above and copy it manually.';
    } finally {
      busy = false;
    }
  }
</script>

<div class="agent">
  {#if setup}
    <p class="muted">Give your agent access to your processed clips so it can answer questions and show moments in the viewer.</p>
    <label>
      Agent
      <select bind:value={client} onchange={reset} disabled={busy}>
        <option value="claude-desktop">Claude Desktop</option>
        <option value="cursor">Cursor</option>
        <option value="codex">Codex CLI</option>
        <option value="claude_code">Claude Code</option>
        <option value="other">Other MCP client</option>
      </select>
    </label>
    {#if desktop}
      <div class="row">
        <button class="primary" onclick={install} disabled={busy}>Add to {name}</button>
        <button class="quiet" aria-expanded={manual} disabled={busy} onclick={() => (manual = !manual)}>
          {manual ? 'Hide manual setup' : 'Manual setup'}
        </button>
      </div>
    {/if}
    {#if !desktop || manual}
      <p class="muted">{command
        ? (client === 'claude_code' ? 'Run this in the project where you use Claude Code.' : 'Run this once in Terminal, then start a new Codex session.')
        : 'Add the motion-study entry to your agent’s MCP server settings, then restart the agent.'}</p>
      <pre class="selectable">{text}</pre>
      <button class="copy" onclick={copy} disabled={busy}>Copy {command ? 'command' : 'configuration'}</button>
    {/if}
  {:else if !error}
    <p class="muted">Loading agent setup…</p>
  {/if}
  {#if error}
    <p role="alert" class="error selectable">{error}</p>
    {#if !setup}<button class="copy" onclick={load}>Try again</button>{/if}
  {/if}
  <div role="status">{message}</div>
  {#if setup}
    <p class="dim">After setup, ask your agent “Which clips are in my Motion Study library?”</p>
  {/if}
</div>

<style>
  .agent { display: grid; gap: 0.75rem; max-width: 44rem; min-width: 0; }
  p { margin: 0; }
  label { display: grid; gap: 0.25rem; max-width: 18rem; font-size: var(--step--1); }
  select { font-size: var(--step-0); }
  .row { display: flex; gap: 0.5rem; flex-wrap: wrap; }
  .copy { justify-self: start; }
  pre {
    margin: 0;
    padding: 0.85rem 1rem;
    background: var(--plate-deep);
    border-radius: 6px;
    font-size: var(--step--1);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    color: var(--silver);
  }
  .error { color: var(--alert); }
  .dim, [role='status'] { font-size: var(--step--1); }
  [role='status']:empty { display: none; }
</style>
