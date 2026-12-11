<script lang="ts">
  import { onMount } from 'svelte';
  import { open } from '@tauri-apps/plugin-dialog';
  import { getCurrentWebview } from '@tauri-apps/api/webview';
  import { api, fileUrl, ACCEPTED_EXTENSIONS, type ClipSummary, type ProbeResult } from '$lib/api';
  import { formatDuration, formatWait } from '$lib/motion';

  let {
    onprocess,
    onopen,
    onsettings,
  }: { onprocess: (probe: ProbeResult) => void; onopen: (id: string) => void; onsettings: () => void } = $props();

  let hovering = $state(false);
  let probing = $state(false);
  let probe = $state<ProbeResult | null>(null);
  let failure = $state<string | null>(null);
  let clips = $state<ClipSummary[]>([]);

  onMount(() => {
    api.listClips().then((list) => (clips = list));
    const stop = getCurrentWebview().onDragDropEvent((event) => {
      const { type } = event.payload;
      if (type === 'enter' || type === 'over') hovering = true;
      else if (type === 'leave') hovering = false;
      else if (type === 'drop') {
        hovering = false;
        const [first] = event.payload.paths;
        if (first) check(first);
      }
    });
    return () => {
      stop.then((fn) => fn());
    };
  });

  async function choose() {
    const picked = await open({
      multiple: false,
      filters: [{ name: 'Video', extensions: [...ACCEPTED_EXTENSIONS, ...ACCEPTED_EXTENSIONS.map((e) => e.toUpperCase())] }],
    });
    if (typeof picked === 'string') check(picked);
  }

  async function check(path: string) {
    probing = true;
    failure = null;
    probe = null;
    try {
      const result = await api.probe(path);
      if (result.ok) probe = result;
      else failure = result.message ?? 'This video can’t be processed.';
    } catch (error) {
      failure = String(error);
    } finally {
      probing = false;
    }
  }

  const date = (iso: string) =>
    new Date(iso).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
</script>

<section class="intake">
  <div class="plate" class:hovering class:chosen={!!probe}>
    {#if probe}
      <div class="chosen-clip">
        <!-- svelte-ignore a11y_media_has_caption -->
        <video src={fileUrl(probe.path)} muted preload="metadata" playsinline></video>
        <div class="facts">
          <h1 class="selectable">{probe.name}</h1>
          <dl>
            <div><dt>Length</dt><dd>{formatDuration(probe.duration_s ?? 0)}</dd></div>
            <div><dt>Frames</dt><dd>{probe.frame_count} at {probe.fps?.toFixed(2)} per second</dd></div>
            <div><dt>Picture</dt><dd>{probe.width} × {probe.height}, {probe.codec}</dd></div>
            <div><dt>Processing</dt><dd>{formatWait(probe.estimated_seconds).replace(' left', '')}</dd></div>
          </dl>
          {#if probe.warning}<p class="warning">{probe.warning}</p>{/if}
          <div class="actions">
            <button class="primary" onclick={() => probe && onprocess(probe)}>Process video</button>
            <button onclick={choose}>Choose a different video</button>
          </div>
        </div>
      </div>
    {:else}
      <div class="empty">
        <button class="primary upload" onclick={choose} disabled={probing}>
          {probing ? 'Checking video…' : 'Upload video'}
        </button>
        <p class="dim">MP4, MOV or M4V (H.264 or HEVC)</p>
        {#if failure}<p class="alert selectable" role="alert">{failure}</p>{/if}
      </div>
    {/if}
  </div>

  <aside class="library">
    <div class="library-head">
      <h2>Processed clips</h2>
      <button class="quiet" onclick={onsettings}>External agents</button>
    </div>
    {#if clips.length === 0}
      <p class="dim">Clips you process appear here, ready to reopen.</p>
    {:else}
      <ul>
        {#each clips as clip (clip.id)}
          <li>
            <button class="clip" onclick={() => onopen(clip.id)}>
              {#if clip.thumbnail}<img src={fileUrl(clip.thumbnail)} alt="" />{/if}
              <span class="meta">
                <span class="title">{clip.title}</span>
                <span class="dim">{formatDuration(clip.duration_s)}, {date(clip.created)}</span>
                <span class="dim">{clip.has_3d ? clip.model.label : '2D joints only'}</span>
              </span>
            </button>
          </li>
        {/each}
      </ul>
    {/if}
  </aside>
</section>

<style>
  .intake { height: 100%; display: grid; grid-template-columns: 1fr 21rem; }
  .plate {
    margin: 1rem 0 2rem 2rem;
    border: 1.5px dashed var(--rule-strong);
    border-radius: 14px;
    display: grid;
    align-items: center;
    padding: 3rem 4rem;
    transition: border-color 150ms, background-color 150ms;
  }
  .plate.hovering { border-color: var(--white); background: var(--plate-raised); }
  .plate.chosen { border-style: solid; border-color: var(--rule); }
  .empty { display: grid; justify-items: center; gap: 0.75rem; text-align: center; }
  .upload { font-size: var(--step-1); padding: 0.8rem 1.6rem; }
  .empty p { margin: 0; font-size: var(--step--1); }
  h1 { font-size: var(--step-3); font-weight: 600; letter-spacing: -0.02em; line-height: 1.1; margin: 0 0 1rem; word-break: break-word; }
  .actions { display: flex; gap: 0.75rem; flex-wrap: wrap; }
  .alert { color: var(--alert); margin-top: 1.25rem; }
  .warning { color: var(--silver); margin: 0 0 1rem; }
  .chosen-clip { display: grid; grid-template-columns: minmax(12rem, 22rem) 1fr; gap: 3rem; align-items: center; }
  video { width: 100%; max-height: 60vh; border-radius: 8px; background: var(--plate-deep); }
  dl { display: grid; gap: 0.4rem; margin: 0 0 1.5rem; }
  dl div { display: grid; grid-template-columns: 7rem 1fr; }
  dt { color: var(--silver); }
  dd { margin: 0; }
  .library { padding: 1rem 1.5rem 2rem; overflow: auto; }
  .library-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.75rem; }
  h2 { font-size: var(--step-0); font-weight: 600; margin: 0; }
  ul { list-style: none; padding: 0; margin: 0; display: grid; gap: 0.25rem; }
  .clip {
    width: 100%;
    display: grid;
    grid-template-columns: 4.25rem 1fr;
    gap: 0.85rem;
    text-align: left;
    border: 0;
    padding: 0.5rem;
    border-radius: 8px;
  }
  .clip img { width: 4.25rem; height: 4.25rem; object-fit: cover; border-radius: 4px; background: var(--plate-deep); }
  .meta { display: grid; align-content: center; font-size: var(--step--1); }
  .title { font-size: var(--step-0); font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  @container (max-width: 62rem) {
    .intake { grid-template-columns: minmax(0, 1fr) 17rem; }
    .plate { padding: 1.25rem; margin-left: 1rem; }
    .chosen-clip { grid-template-columns: 1fr; gap: 1rem; max-height: 100%; overflow: auto; }
    .chosen-clip video { max-height: 22vh; }
    .library { padding-inline: 1rem; }
    .library-head { flex-wrap: wrap; }
  }
</style>
