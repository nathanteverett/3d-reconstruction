<script lang="ts">
  import type { Moment } from '$lib/api';
  import { jointLabel } from '$lib/motion';
  import AgentSetup from './AgentSetup.svelte';

  let {
    moments,
    agentSeen,
    onseek,
    onclear,
  }: { moments: Moment[]; agentSeen: boolean; onseek: (m: Moment) => void; onclear: () => void } = $props();

  let showSetup = $state(false);
</script>

<div class="moments">
  <div class="head">
    <h2>Agent moments</h2>
    <span class="status" class:live={agentSeen}>{agentSeen ? 'Moment received' : 'Waiting for a moment'}</span>
  </div>

  {#if moments.length}
    <ol>
      {#each moments as moment, i (i)}
        <li>
          <button class="quiet moment" onclick={() => onseek(moment)}>
            <span class="t">{moment.t.toFixed(2)} s</span>
            <span class="note">{moment.note || moment.joints.map(jointLabel).join(', ') || 'Moment'}</span>
          </button>
        </li>
      {/each}
    </ol>
    <button class="quiet clear" onclick={onclear}>Clear moments</button>
  {:else}
    <p class="dim">
      Ask your agent about this clip. When it refers to a moment, it appears here and on the timeline.
    </p>
  {/if}

  <button class="quiet" onclick={() => (showSetup = !showSetup)} aria-expanded={showSetup}>
    {showSetup ? 'Hide agent setup' : 'External agent setup'}
  </button>
  {#if showSetup}<AgentSetup />{/if}
</div>

<style>
  .moments { padding: 1rem 1.25rem; border-left: 1px solid var(--rule); overflow: auto; min-height: 0; display: grid; gap: 0.5rem; align-content: start; }
  .head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; }
  h2 { font-size: var(--step-0); font-weight: 600; margin: 0; }
  .status { font-size: var(--step--1); color: var(--silver-dim); display: flex; gap: 0.4rem; align-items: center; }
  .status::before { content: ''; width: 0.45rem; height: 0.45rem; border-radius: 50%; border: 1.5px solid currentColor; }
  .status.live { color: var(--index); }
  .status.live::before { background: var(--index); }
  p { margin: 0; font-size: var(--step--1); }
  ol { list-style: none; padding: 0; margin: 0; display: grid; }
  .moment { width: 100%; display: grid; grid-template-columns: 4rem 1fr; gap: 0.5rem; text-align: left; padding: 0.35rem 0; color: var(--white); }
  .t { font-variant-numeric: tabular-nums; color: var(--index); font-weight: 600; }
  .note { color: var(--silver); }
  .moment:hover .note { color: var(--white); }
  .clear { justify-self: start; font-size: var(--step--1); padding-left: 0; }
  .moments > button.quiet:last-of-type { justify-self: start; padding-left: 0; }
</style>
