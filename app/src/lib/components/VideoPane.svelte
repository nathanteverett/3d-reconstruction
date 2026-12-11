<script lang="ts">
  import { onMount } from 'svelte';
  import { MotionData, SIDE_COLOURS, edgeSide, sideOf } from '$lib/motion';
  import { smoothOverlay } from '$lib/overlay';

  let {
    data,
    src,
    frame,
    selected,
    agentJoints,
    video = $bindable(),
    isSeeking = () => false,
    ontime,
    onplaying,
  }: {
    data: MotionData;
    src: string | null;
    frame: number;
    selected: Set<string>;
    agentJoints: Set<string>;
    video?: HTMLVideoElement;
    isSeeking?: () => boolean;
    ontime: (t: number) => void;
    onplaying: (playing: boolean) => void;
  } = $props();

  let canvas: HTMLCanvasElement;
  let box: HTMLDivElement;
  let showOverlay = $state(true);
  let smooth = $state(true);
  const displayPixels = $derived(smoothOverlay(data));

  onMount(() => {
    const resize = new ResizeObserver(() => draw());
    resize.observe(box);
    return () => {
      resize.disconnect();
    };
  });

  $effect(() => {
    const el = video;
    if (!el || !('requestVideoFrameCallback' in el)) return;
    let handle = 0;
    const tick = (_now: number, meta: VideoFrameCallbackMetadata) => {
      if (!el.paused && !el.seeking && !isSeeking()) {
        ontime(meta.mediaTime);
      }
      handle = el.requestVideoFrameCallback(tick);
    };
    handle = el.requestVideoFrameCallback(tick);
    return () => {
      if (handle) el.cancelVideoFrameCallback(handle);
    };
  });

  $effect(() => {
    // Redraw whenever the frame, selection or overlay toggle changes.
    void frame; void selected; void agentJoints; void showOverlay; void smooth; void displayPixels;
    draw();
  });

  /** Where the picture sits inside the element (object-fit: contain). */
  function pictureRect() {
    const [iw, ih] = data.imageSize;
    const w = box.clientWidth;
    const h = box.clientHeight;
    const scale = Math.min(w / iw, h / ih);
    return { x: (w - iw * scale) / 2, y: (h - ih * scale) / 2, scale };
  }

  function draw() {
    if (!canvas || !box) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = box.clientWidth * dpr;
    canvas.height = box.clientHeight * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, box.clientWidth, box.clientHeight);
    if (!showOverlay || !data.has2d) return;
    const r = pictureRect();
    const at = (j: number) => {
      const offset = (frame * data.joints.length + j) * 2;
      const p = smooth
        ? (Number.isFinite(displayPixels[offset]) && Number.isFinite(displayPixels[offset + 1])
          ? [displayPixels[offset], displayPixels[offset + 1]] : null)
        : data.pixel(frame, j);
      return p ? [r.x + p[0] * r.scale, r.y + p[1] * r.scale] : null;
    };
    ctx.lineCap = 'round';
    for (const [a, b] of data.edges) {
      const pa = at(a);
      const pb = at(b);
      if (!pa || !pb) continue;
      ctx.strokeStyle = SIDE_COLOURS[edgeSide(data.joints[a], data.joints[b])];
      ctx.globalAlpha = 0.9;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(pa[0], pa[1]);
      ctx.lineTo(pb[0], pb[1]);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    data.joints.forEach((joint, j) => {
      const p = at(j);
      if (!p) return;
      const isSelected = selected.has(joint);
      ctx.fillStyle = SIDE_COLOURS[sideOf(joint)];
      ctx.beginPath();
      ctx.arc(p[0], p[1], isSelected ? 6 : 4, 0, Math.PI * 2);
      ctx.fill();
      if (isSelected) {
        ctx.strokeStyle = '#f2f3ee';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(p[0], p[1], 10, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (agentJoints.has(joint)) {
        ctx.strokeStyle = '#e8c547';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(p[0], p[1], 15, 0, Math.PI * 2);
        ctx.stroke();
      }
    });
  }
</script>

<div class="pane" bind:this={box}>
  {#if src}
    <!-- svelte-ignore a11y_media_has_caption -->
    <video
      bind:this={video}
      {src}
      preload="auto"
      playsinline
      onplay={() => onplaying(true)}
      onpause={() => onplaying(false)}
      ontimeupdate={() => {
        if (video && typeof video.requestVideoFrameCallback !== 'function' && !video.paused && !video.seeking && !isSeeking()) {
          ontime(video.currentTime);
        }
      }}
    ></video>
  {:else}
    <p class="missing muted">The original video isn’t at its saved location, so only the joints are shown.</p>
  {/if}
  <canvas bind:this={canvas} aria-hidden="true"></canvas>
  <div class="overlay-controls">
    <label><input type="checkbox" bind:checked={showOverlay} /> 2D joints</label>
    <label title="Smooths the display using nearby frames. Model inputs, 3D positions and exported measurements stay unchanged.">
      <input type="checkbox" bind:checked={smooth} disabled={!showOverlay || !data.has2d} /> Smooth overlay
    </label>
  </div>
</div>

<style>
  .pane { position: relative; background: var(--plate-deep); overflow: hidden; min-height: 0; }
  video, canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
  video { object-fit: contain; }
  canvas { pointer-events: none; }
  .missing { position: absolute; top: 1rem; left: 1rem; right: 1rem; margin: 0; }
  .overlay-controls {
    position: absolute;
    left: 0.75rem;
    bottom: 0.75rem;
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    align-items: center;
    font-size: var(--step--1);
    color: var(--silver);
    background: rgba(47, 51, 55, 0.8);
    padding: 0.3rem 0.6rem;
    border-radius: 6px;
  }
  .overlay-controls label { display: flex; gap: 0.4rem; align-items: center; }
  .overlay-controls input { accent-color: var(--white); margin: 0; }
</style>
