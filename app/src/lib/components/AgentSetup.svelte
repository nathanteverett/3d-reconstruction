<script lang="ts">
  import { onMount } from 'svelte';
  import { api, type AgentSetup } from '$lib/api';

  let setup = $state<AgentSetup | null>(null);
  let copied = $state<string | null>(null);
  let tab = $state<'desktop' | 'code'>('desktop');

  onMount(async () => {
    setup = await api.agentSetup();
  });

  const text = $derived(
    setup ? (tab === 'desktop' ? JSON.stringify(setup.json, null, 2) : setup.claude_code) : ''
  );

  async function copy() {
    await navigator.clipboard.writeText(text);
    copied = tab;
    setTimeout(() => (copied = null), 1600);
  }
</script>

{#if setup}
  <div class="agent">
    <p class="muted">
      Ask questions in your own agent. It reads your processed clips through these tools and can move this
      window to the moment it is talking about.
    </p>
    <div class="tabs" role="tablist">
      <button role="tab" class="quiet" class:active={tab === 'desktop'} aria-selected={tab === 'desktop'}
        onclick={() => (tab = 'desktop')}>Claude Desktop, Cursor and others</button>
      <button role="tab" class="quiet" class:active={tab === 'code'} aria-selected={tab === 'code'}
        onclick={() => (tab = 'code')}>Claude Code</button>
    </div>
    <pre class="selectable">{text}</pre>
    <div class="row">
      <button onclick={copy}>{copied === tab ? 'Copied' : 'Copy'}</button>
      <span class="dim">
        {tab === 'desktop' ? 'Add this to the agent’s MCP server settings, then restart it.' : 'Run this once in a terminal.'}
      </span>
    </div>
  </div>
{/if}

<style>
  .agent { display: grid; gap: 0.75rem; max-width: 44rem; }
  p { margin: 0; }
  .tabs { display: flex; gap: 0.25rem; border-bottom: 1px solid var(--rule); }
  .tabs button { border-radius: 0; padding: 0.4rem 0.5rem; border-bottom: 2px solid transparent; margin-bottom: -1px; }
  .tabs button.active { color: var(--white); border-bottom-color: var(--white); }
  pre {
    margin: 0;
    padding: 0.85rem 1rem;
    background: var(--plate-deep);
    border-radius: 6px;
    font-size: var(--step--1);
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-all;
    font-family: ui-monospace, 'SF Mono', Menlo, monospace;
    color: var(--silver);
  }
  .row { display: flex; gap: 0.75rem; align-items: center; font-size: var(--step--1); }
</style>
