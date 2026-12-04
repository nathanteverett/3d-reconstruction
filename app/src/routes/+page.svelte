<script lang="ts">
  import { onMount } from 'svelte';
  import { api, onAgentMoment, type Moment, type ProbeResult } from '$lib/api';
  import Setup from '$lib/components/Setup.svelte';
  import Intake from '$lib/components/Intake.svelte';
  import Processing from '$lib/components/Processing.svelte';
  import Evaluation from '$lib/components/Evaluation.svelte';

  type Screen = 'loading' | 'setup' | 'intake' | 'processing' | 'evaluation';

  let screen = $state<Screen>('loading');
  let video = $state<ProbeResult | null>(null);
  let clipId = $state<string | null>(null);
  let incoming = $state<{ moment: Moment; nonce: number } | null>(null);
  let agentSeen = $state(false);
  let engineReady = $state(false);
  let nonce = 0;

  onMount(() => {
    api
      .doctor()
      .then((report) => {
        // An agent moment may already have opened a clip while the check ran.
        engineReady = report.ok;
        if (screen === 'loading') screen = report.ok ? 'intake' : 'setup';
      })
      .catch(() => {
        if (screen === 'loading') screen = 'setup';
      });
    const stop = onAgentMoment((moment) => {
      agentSeen = true;
      if (screen === 'processing' || screen === 'setup') return; // saved on disk; shown when the clip opens
      clipId = moment.clip_id;
      incoming = { moment, nonce: ++nonce };
      screen = 'evaluation';
    });
    return () => {
      stop.then((fn) => fn());
    };
  });

  const openClip = (id: string) => {
    clipId = id;
    incoming = null;
    screen = 'evaluation';
  };
</script>

<div class="titlebar" data-tauri-drag-region>
  <span class="wordmark" data-tauri-drag-region>Motion Study</span>
</div>

<main>
  {#if screen === 'setup'}
    <Setup ready={engineReady} onready={() => { engineReady = true; screen = 'intake'; }} />
  {:else if screen === 'intake'}
    <Intake
      onprocess={(probe) => {
        video = probe;
        screen = 'processing';
      }}
      onopen={openClip}
      onsettings={() => (screen = 'setup')}
    />
  {:else if screen === 'processing' && video}
    <Processing
      {video}
      ondone={openClip}
      onback={() => (screen = 'intake')}
    />
  {:else if screen === 'evaluation' && clipId}
    {#key clipId}
      <Evaluation {clipId} {incoming} {agentSeen} onback={() => (screen = 'intake')} />
    {/key}
  {/if}
</main>

<style>
  .titlebar {
    position: fixed;
    inset: 0 0 auto 0;
    height: var(--titlebar);
    display: flex;
    align-items: center;
    padding-left: 5.5rem; /* clear the window controls */
    z-index: 10;
  }
  .wordmark {
    font-size: var(--step--1);
    font-weight: 600;
    letter-spacing: 0.01em;
    color: var(--silver);
  }
  main {
    position: fixed;
    inset: var(--titlebar) 0 0 0;
  }
</style>
