<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import { api, onEngine, type EngineEvent, type ProbeResult } from '$lib/api';
  import { formatWait, edgeSide, SIDE_COLOURS } from '$lib/motion';

  let { video, ondone, onback }: { video: ProbeResult; ondone: (id: string) => void; onback: () => void } = $props();

  const JOINTS = ['head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
    'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle'];
  const EDGES: [number, number][] = [[0, 1], [0, 2], [1, 2], [1, 3], [3, 5], [2, 4], [4, 6], [1, 7], [2, 8], [7, 8],
    [7, 9], [9, 11], [8, 10], [10, 12]];

  const STAGES = [
    { key: 'loading_models', label: 'Loading the 2D models' },
    { key: 'detecting_2d', label: 'Finding the person and their joints' },
    { key: 'reconstructing_3d', label: 'Reconstructing 3D' },
    { key: 'writing', label: 'Saving the motion file' },
  ];

  let states = $state<Record<string, 'waiting' | 'active' | 'done' | 'skipped'>>(
    Object.fromEntries(STAGES.map((s) => [s.key, 'waiting']))
  );
  let notes = $state<Record<string, string>>({});
  let frame = $state(0);
  let total = $state(untrack(() => video.frame_count ?? 0));
  let eta = $state<number | null>(null);
  let failure = $state<{ code: string; message: string } | null>(null);
  let cancelling = $state(false);
  let canvas: HTMLCanvasElement;
  let figures: { frame: number; joints: [number, number][] }[] = [];
  let aspect = untrack(() => (video.width ?? 1) / (video.height ?? 1));

  const handle = (event: EngineEvent) => {
    switch (event.event) {
      case 'stage':
        states[event.stage] = event.state;
        if (event.note) notes[event.stage] = event.note;
        else if (event.stage === 'reconstructing_3d' && event.model) notes[event.stage] = event.model;
        if (event.total) total = event.total;
        break;
      case 'progress':
        frame = event.frame;
        total = event.total;
        eta = event.eta_s;
        if (event.image_size) aspect = event.image_size[0] / event.image_size[1];
        if (event.preview) {
          figures.push({ frame: event.frame, joints: event.preview });
          draw();
        }
        break;
      case 'done':
        ondone(event.clip_id);
        break;
      case 'error':
        failure = { code: event.code, message: event.message };
        break;
      case 'cancelled':
        onback();
        break;
    }
  };

  onMount(() => {
    const stop = onEngine(handle);
    stop.then(() => api.start(video.path).catch((error) => (failure = { code: 'start', message: String(error) })));
    const resize = new ResizeObserver(() => draw());
    resize.observe(canvas);
    return () => {
      resize.disconnect();
      stop.then((fn) => fn());
    };
  });

  /**
   * The chronophotograph: every preview is a stick figure laid along the strip by its frame number,
   * so the athlete's movement accumulates left to right like a Marey plate. Older figures fade back;
   * the newest is drawn in full colour.
   */
  function draw() {
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const { clientWidth: w, clientHeight: h } = canvas;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const figureH = h * 0.78;
    const figureW = figureH * aspect;
    const top = (h - figureH) / 2;
    const span = Math.max(1, w - figureW);
    const count = Math.max(total, 1);

    ctx.strokeStyle = 'rgba(201, 204, 198, 0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, top + figureH + 12.5);
    ctx.lineTo(w, top + figureH + 12.5);
    ctx.stroke();

    figures.forEach((figure, i) => {
      const latest = i === figures.length - 1;
      const left = (figure.frame / count) * span;
      const px = (p: [number, number]) => [left + p[0] * figureW, top + p[1] * figureH] as const;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      for (const [a, b] of EDGES) {
        const [ax, ay] = px(figure.joints[a]);
        const [bx, by] = px(figure.joints[b]);
        ctx.strokeStyle = latest ? SIDE_COLOURS[edgeSide(JOINTS[a], JOINTS[b])] : 'rgba(242, 243, 238, 0.2)';
        ctx.lineWidth = latest ? 2.5 : 1.25;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.stroke();
      }
      if (latest) {
        const [hx, hy] = px(figure.joints[0]);
        ctx.fillStyle = SIDE_COLOURS.centre;
        ctx.beginPath();
        ctx.arc(hx, hy, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }

  async function cancel() {
    cancelling = true;
    await api.cancel();
  }

  const percent = $derived(total ? Math.min(100, (frame / total) * 100) : 0);
</script>

<section class="processing">
  <div class="side">
    <h1 class="selectable">{video.name}</h1>
    <ol>
      {#each STAGES as stage (stage.key)}
        <li class={states[stage.key]}>
          <span class="mark" aria-hidden="true"></span>
          <div>
            <span>{stage.label}</span>
            {#if stage.key === 'detecting_2d' && states[stage.key] === 'active'}
              <span class="muted">Frame {frame} of {total}</span>
              <span class="dim">{formatWait(eta)}</span>
              <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round(percent)}>
                <div style:width="{percent}%"></div>
              </div>
            {:else if notes[stage.key]}
              <span class="dim">{notes[stage.key]}</span>
            {/if}
          </div>
        </li>
      {/each}
    </ol>

    {#if failure}
      <div class="failure" role="alert">
        <p class="selectable">{failure.message}</p>
        <button class="primary" onclick={onback}>Try another video</button>
      </div>
    {:else}
      <button onclick={cancel} disabled={cancelling}>{cancelling ? 'Cancelling…' : 'Cancel'}</button>
    {/if}
  </div>

  <div class="strip">
    <canvas bind:this={canvas} aria-label="Detected poses so far, laid out over time"></canvas>
    {#if figures.length === 0 && !failure}
      <p class="preview-placeholder dim">The detected poses will build up here as the video is read.</p>
    {/if}
  </div>
</section>

<style>
  .processing { height: 100%; display: grid; grid-template-columns: 22rem 1fr; }
  .side { padding: 1.5rem 2rem 2rem; display: flex; flex-direction: column; gap: 2rem; border-right: 1px solid var(--rule); }
  h1 { font-size: var(--step-2); font-weight: 600; letter-spacing: -0.015em; margin: 0; word-break: break-word; }
  ol { list-style: none; margin: 0; padding: 0; display: grid; gap: 1.1rem; }
  li { display: grid; grid-template-columns: 1rem 1fr; gap: 0.75rem; color: var(--silver-dim); }
  li div { display: grid; gap: 0.2rem; font-variant-numeric: tabular-nums; }
  li.active, li.done { color: var(--white); }
  .mark { width: 0.6rem; height: 0.6rem; border-radius: 50%; margin-top: 0.45rem; border: 1.5px solid currentColor; }
  li.active .mark { background: var(--white); box-shadow: 0 0 0 4px rgba(242, 243, 238, 0.15); }
  li.done .mark { background: var(--silver); border-color: var(--silver); }
  li.skipped .mark { border-style: dashed; }
  .bar { height: 3px; background: var(--rule); border-radius: 2px; margin-top: 0.4rem; overflow: hidden; }
  .bar div { height: 100%; background: var(--white); transition: width 300ms linear; }
  .failure { display: grid; gap: 1rem; justify-items: start; }
  .failure p { margin: 0; color: var(--alert); }
  .side > button { align-self: flex-start; }
  .strip { position: relative; background: var(--plate-deep); }
  canvas { position: absolute; inset: 2rem; width: calc(100% - 4rem); height: calc(100% - 4rem); }
  .preview-placeholder { position: absolute; left: 2.5rem; bottom: 2rem; margin: 0; }
</style>
