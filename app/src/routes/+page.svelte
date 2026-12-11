<script lang="ts">
  import { onMount } from 'svelte';
  import { api, onAgentMoment, type Moment, type ProbeResult } from '$lib/api';
  import ChatPanel from '$lib/components/ChatPanel.svelte';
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
  let chatOpen = $state(true);
  let playhead = $state(0);
  let clipTitle = $state('');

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
      if (clipId !== moment.clip_id) { playhead = moment.t; clipTitle = ''; }
      clipId = moment.clip_id;
      incoming = { moment, nonce: ++nonce };
      screen = 'evaluation';
    });
    return () => {
      stop.then((fn) => fn());
    };
  });

  const openClip = (id: string) => {
    playhead = 0;
    clipTitle = '';
    clipId = id;
    incoming = null;
    screen = 'evaluation';
  };
</script>

<div class="titlebar" data-tauri-drag-region>
  <span class="wordmark" data-tauri-drag-region>Motion Study</span>
  <button class="quiet chat-toggle" aria-controls="motion-chat" aria-expanded={chatOpen}
    onclick={() => (chatOpen = !chatOpen)}>{chatOpen ? 'Hide chat' : 'Open chat'}</button>
</div>

<main class:with-chat={chatOpen}>
  <div class="workspace">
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
      <Evaluation bind:time={playhead} bind:clipTitle {clipId} {incoming} {agentSeen} onback={() => (screen = 'intake')} />
    {/key}
  {/if}
  </div>
  <div class="chat-pane" id="motion-chat" hidden={!chatOpen}>
    <ChatPanel clipId={screen === 'evaluation' ? clipId : null} {clipTitle} time={playhead} />
  </div>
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
  .chat-toggle { margin-left: auto; margin-right: 0.8rem; font-size: var(--step--1); }
  .workspace, .chat-pane { min-width: 0; min-height: 0; }
  .workspace { container-type: inline-size; overflow: hidden; }
  main.with-chat { grid-template-columns: minmax(0, 1fr) clamp(19rem, 25vw, 25rem); }
  main {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    position: fixed;
    inset: var(--titlebar) 0 0 0;
  }
</style>
