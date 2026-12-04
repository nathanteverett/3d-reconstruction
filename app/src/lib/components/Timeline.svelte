<script lang="ts">
  import type { Moment } from '$lib/api';

  let {
    time,
    duration,
    playing,
    moments,
    ontoggle,
    onseek,
    onstep,
  }: {
    time: number;
    duration: number;
    playing: boolean;
    moments: Moment[];
    ontoggle: () => void;
    onseek: (t: number) => void;
    onstep: (delta: number) => void;
  } = $props();

  let track: HTMLDivElement;
  let dragging = false;

  const fraction = (t: number) => (duration > 0 ? Math.min(1, Math.max(0, t / duration)) : 0);

  function seekFrom(event: PointerEvent) {
    const rect = track.getBoundingClientRect();
    onseek(((event.clientX - rect.left) / rect.width) * duration);
  }
</script>

<div class="timeline">
  <button class="play" onclick={ontoggle} aria-label={playing ? 'Pause' : 'Play'}>
    {#if playing}
      <svg viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="2" width="3.5" height="12" rx="1" /><rect x="9.5" y="2" width="3.5" height="12" rx="1" /></svg>
    {:else}
      <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11a.6.6 0 0 0 .9.5l9-5.5a.6.6 0 0 0 0-1l-9-5.5a.6.6 0 0 0-.9.5z" /></svg>
    {/if}
  </button>
  <button class="quiet step" onclick={() => onstep(-1)} aria-label="Previous frame">‹</button>
  <button class="quiet step" onclick={() => onstep(1)} aria-label="Next frame">›</button>

  <div
    class="track"
    bind:this={track}
    role="slider"
    tabindex="0"
    aria-label="Time"
    aria-valuemin="0"
    aria-valuemax={duration}
    aria-valuenow={time}
    aria-valuetext="{time.toFixed(2)} seconds"
    onpointerdown={(e) => { dragging = true; track.setPointerCapture(e.pointerId); seekFrom(e); }}
    onpointermove={(e) => dragging && seekFrom(e)}
    onpointerup={() => (dragging = false)}
    onkeydown={(e) => {
      if (e.key === 'ArrowLeft') { e.preventDefault(); onstep(-1); }
      if (e.key === 'ArrowRight') { e.preventDefault(); onstep(1); }
    }}
  >
    <div class="rail"></div>
    <div class="fill" style:width="{fraction(time) * 100}%"></div>
    {#each moments as moment, i (i)}
      <button
        class="marker"
        style:left="{fraction(moment.t) * 100}%"
        title={moment.note || `Agent moment at ${moment.t.toFixed(2)} s`}
        aria-label="Agent moment at {moment.t.toFixed(2)} seconds"
        onpointerdown={(e) => e.stopPropagation()}
        onclick={() => onseek(moment.t)}
      ></button>
    {/each}
    <div class="head" style:left="{fraction(time) * 100}%"></div>
  </div>

  <span class="clock"><strong>{time.toFixed(2)}</strong> <span class="dim">/ {duration.toFixed(2)} s</span></span>
</div>

<style>
  .timeline { display: flex; align-items: center; gap: 0.5rem; padding: 0.75rem 1.25rem; border-top: 1px solid var(--rule); }
  .play { width: 2.25rem; height: 2.25rem; padding: 0; display: grid; place-items: center; border-radius: 50%; }
  .play svg { width: 0.9rem; height: 0.9rem; fill: var(--white); }
  .step { font-size: 1.3rem; line-height: 1; padding: 0.2rem 0.4rem; }
  .track { position: relative; flex: 1; height: 2rem; margin: 0 0.75rem; cursor: pointer; touch-action: none; }
  .rail, .fill { position: absolute; top: 50%; height: 3px; margin-top: -1.5px; border-radius: 2px; left: 0; }
  .rail { right: 0; background: var(--rule-strong); }
  .fill { background: var(--silver); }
  .head {
    position: absolute;
    top: 50%;
    width: 2px;
    height: 1.5rem;
    margin: -0.75rem 0 0 -1px;
    background: var(--white);
    border-radius: 1px;
    pointer-events: none;
  }
  .marker {
    position: absolute;
    top: 0.1rem;
    width: 0.7rem;
    height: 0.7rem;
    margin-left: -0.35rem;
    padding: 0;
    border: 0;
    border-radius: 50%;
    background: var(--index);
  }
  .marker:hover { transform: scale(1.3); background: var(--index); }
  .clock { font-variant-numeric: tabular-nums; min-width: 8.5rem; text-align: right; font-size: var(--step-0); }
  .clock strong { font-weight: 600; }
</style>
