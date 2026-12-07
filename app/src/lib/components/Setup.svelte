<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import { api, type DoctorReport } from '$lib/api';
  import AgentSetup from './AgentSetup.svelte';

  // `ready`: the engine already passed its checks this session, so go straight to the agent setup.
  let { onready, ready = false }: { onready: () => void; ready?: boolean } = $props();

  let report = $state<DoctorReport | null>(null);
  let failure = $state<string | null>(null);
  let checking = $state(!untrack(() => ready));
  let command = $state('');
  let copied = $state(false);
  let checkedOnce = $state(false);

  onMount(async () => {
    command = await api.installCommand();
    if (!ready) await check();
  });

  async function check() {
    checking = true;
    failure = null;
    try {
      report = await api.doctor();
    } catch (error) {
      report = null;
      failure = String(error);
    } finally {
      checking = false;
      checkedOnce = true;
    }
  }

  async function copy() {
    await navigator.clipboard.writeText(command);
    copied = true;
    setTimeout(() => (copied = false), 1600);
  }

  const problems = $derived(report ? report.checks.filter((item) => !item.ok) : []);
  const detail = (value: unknown) => (typeof value === 'string' ? value : '');
</script>

<section class="setup">
  {#if checking && !checkedOnce}
    <p class="muted">Checking the engine…</p>
  {:else if ready || report?.ok}
    <header>
      <h1>Connect an agent</h1>
    </header>
    <AgentSetup />
    <button class="primary done" onclick={onready}>Done</button>
  {:else}
    <header>
      <h1>Install Motion Study</h1>
      <p class="muted">
        Run the installer once. It prepares the app and its models automatically.
        Then add a video and connect your agent.
      </p>
    </header>
    <pre class="selectable">{command}</pre>
    <div class="row">
      <button onclick={copy}>{copied ? 'Copied' : 'Copy'}</button>
      <button onclick={check} disabled={checking}>{checking ? 'Checking…' : 'Check again'}</button>
    </div>
    <div class="problems">
      {#if failure}<p class="alert selectable">{failure}</p>{/if}
      {#each problems as item (item.key)}
        <p><span class="silver">{item.label}:</span> <span class="alert selectable">{detail(item.detail)}</span></p>
      {/each}
    </div>
  {/if}
</section>

<style>
  .setup { height: 100%; overflow: auto; padding: 2rem 3rem 3rem; display: grid; gap: 1rem; align-content: start; max-width: 50rem; }
  header { display: grid; gap: 0.5rem; }
  h1 { font-size: var(--step-3); font-weight: 600; letter-spacing: -0.02em; line-height: 1.1; margin: 0; }
  p { margin: 0; }
  pre {
    margin: 0;
    padding: 0.85rem 1rem;
    background: var(--plate-deep);
    border-radius: 6px;
    font-size: var(--step--1);
    white-space: pre-wrap;
    word-break: break-all;
  }
  .row { display: flex; gap: 0.5rem; }
  .problems { display: grid; gap: 0.4rem; font-size: var(--step--1); margin-top: 0.5rem; }
  .silver { color: var(--silver); }
  .alert { color: var(--alert); }
  .done { justify-self: start; margin-top: 0.5rem; }
</style>
