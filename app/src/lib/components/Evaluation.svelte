<script lang="ts">
  import { onMount } from 'svelte';
  import { save } from '@tauri-apps/plugin-dialog';
  import { revealItemInDir } from '@tauri-apps/plugin-opener';
  import { api, fileUrl, type LoadedClip, type Moment } from '$lib/api';
  import { MotionData } from '$lib/motion';
  import VideoPane from './VideoPane.svelte';
  import Viewer3D from './Viewer3D.svelte';
  import Timeline from './Timeline.svelte';
  import JointPanel from './JointPanel.svelte';
  import MomentsPanel from './MomentsPanel.svelte';

  let {
    clipId,
    incoming,
    agentSeen,
    onback,
  }: {
    clipId: string;
    incoming: { moment: Moment; nonce: number } | null;
    agentSeen: boolean;
    onback: () => void;
  } = $props();

  let clip = $state<LoadedClip | null>(null);
  let data = $state<MotionData | null>(null);
  let failure = $state<string | null>(null);
  let time = $state(0);
  let playing = $state(false);
  let selected = $state(new Set<string>());
  let agentJoints = $state(new Set<string>());
  let moments = $state<Moment[]>([]);
  let video = $state<HTMLVideoElement | undefined>(undefined);
  let exported = $state<string | null>(null);
  let lastNonce = -1;

  const frame = $derived(data ? data.frameAt(time) : 0);
  const fps = $derived(clip?.summary.fps || 30);

  onMount(() => {
    api
      .loadClip(clipId)
      .then((loaded) => {
        clip = loaded;
        data = new MotionData(loaded.motion);
        moments = loaded.moments;
      })
      .catch((error) => (failure = String(error)));

    const keys = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (target.closest('input, select, textarea, [role="slider"]')) return;
      if (event.key === ' ') { event.preventDefault(); toggle(); }
      if (event.key === 'ArrowLeft') { event.preventDefault(); step(-1); }
      if (event.key === 'ArrowRight') { event.preventDefault(); step(1); }
    };
    window.addEventListener('keydown', keys);
    return () => window.removeEventListener('keydown', keys);
  });

  // A moment from the agent: add it, jump there and ring the joints it named.
  $effect(() => {
    if (!incoming || !data || incoming.nonce === lastNonce) return;
    lastNonce = incoming.nonce;
    const m = incoming.moment;
    if (!moments.some((x) => x.created === m.created && x.t === m.t)) moments = [...moments, m];
    showMoment(m);
  });

  // Without the source video, play from a clock instead.
  $effect(() => {
    if (!playing || video || !data) return;
    let last = performance.now();
    let handle = requestAnimationFrame(function tick(now) {
      time = Math.min(data!.duration, time + (now - last) / 1000);
      last = now;
      if (time >= data!.duration) playing = false;
      else handle = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(handle);
  });

  function seek(t: number) {
    if (!data) return;
    const clamped = Math.min(Math.max(t, 0), data.duration);
    time = clamped;
    // Land inside the frame's display interval so the decoder shows that exact frame.
    if (video) video.currentTime = clamped + 0.25 / fps;
  }

  function seekFrame(f: number) {
    if (!data) return;
    const target = Math.min(Math.max(f, 0), data.frames - 1);
    seek(data.t[target]);
  }

  const step = (delta: number) => {
    pause();
    seekFrame(frame + delta);
  };

  function pause() {
    if (video) video.pause();
    playing = false;
  }

  function toggle() {
    if (video) {
      if (video.paused) {
        if (data && time >= data.duration - 1e-3) seek(0);
        video.play();
      } else video.pause();
    } else {
      if (!playing && data && time >= data.duration - 1e-3) time = 0;
      playing = !playing;
    }
  }

  function showMoment(m: Moment) {
    pause();
    agentJoints = new Set(m.joints);
    if (data) seekFrame(data.nearestFrame(m.t));
  }

  function toggleJoint(joint: string) {
    const next = new Set(selected);
    if (next.has(joint)) next.delete(joint);
    else next.add(joint);
    selected = next;
  }

  async function exportFile() {
    if (!clip) return;
    const destination = await save({
      defaultPath: `${clip.summary.title}.motion.json`,
      filters: [{ name: 'Motion file', extensions: ['json'] }],
    });
    if (!destination) return;
    await api.exportMotion(clipId, destination);
    exported = destination;
    setTimeout(() => (exported = null), 6000);
  }

  async function clearMoments() {
    await api.clearMoments(clipId);
    moments = [];
    agentJoints = new Set();
  }
</script>

{#if failure}
  <section class="problem">
    <h1>This clip couldn’t be opened</h1>
    <p class="alert selectable">{failure}</p>
    <button onclick={onback}>All clips</button>
  </section>
{:else if clip && data}
  <section class="evaluation">
    <header>
      <button class="quiet back" onclick={onback}>All clips</button>
      <h1 class="selectable">{clip.summary.title}</h1>
      <span class="dim">
        {clip.summary.frame_count} frames at {clip.summary.fps.toFixed(2)} per second
        {#if !data.has3d}, 2D joints only{/if}
      </span>
      <span class="spacer"></span>
      {#if exported}
        <button class="quiet" onclick={() => exported && revealItemInDir(exported)}>Exported. Show in Finder</button>
      {/if}
      <button onclick={exportFile}>Export motion file…</button>
    </header>

    <div class="panes">
      <VideoPane
        {data}
        src={clip.source_exists ? fileUrl(clip.summary.source_path) : null}
        {frame}
        {selected}
        {agentJoints}
        bind:video
        ontime={(t) => (time = t)}
        onplaying={(p) => (playing = p)}
      />
      <Viewer3D {data} {frame} {selected} {agentJoints} modelLabel={clip.summary.model.label} />
    </div>

    <Timeline
      {time}
      duration={data.duration}
      {playing}
      {moments}
      ontoggle={toggle}
      onseek={(t) => { pause(); seek(t); }}
      onstep={step}
    />

    <div class="lower">
      <JointPanel {data} {frame} {selected} ontoggle={toggleJoint} />
      <MomentsPanel {moments} {agentSeen} onseek={showMoment} onclear={clearMoments} />
    </div>
  </section>
{/if}

<style>
  .evaluation { height: 100%; display: grid; grid-template-rows: auto minmax(0, 1fr) auto 12.5rem; }
  header { display: flex; align-items: baseline; gap: 1rem; padding: 0.25rem 1.25rem 0.75rem; }
  .back { padding-left: 0; }
  h1 { font-size: var(--step-2); font-weight: 600; letter-spacing: -0.015em; margin: 0; }
  header .dim { font-size: var(--step--1); }
  .spacer { flex: 1; }
  .panes { display: grid; grid-template-columns: 1fr 1fr; gap: 1px; background: var(--rule); min-height: 0; }
  .lower { display: grid; grid-template-columns: 1fr 24rem; border-top: 1px solid var(--rule); min-height: 0; }
  .problem { padding: 3rem; display: grid; gap: 1rem; justify-items: start; }
  .problem h1 { font-size: var(--step-3); }
  .alert { color: var(--alert); margin: 0; }
</style>
