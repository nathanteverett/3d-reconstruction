<script lang="ts">
  import { MotionData, sideOf, shortJointLabel, jointLabel, SIDE_COLOURS } from '$lib/motion';

  let {
    data,
    frame,
    selected,
    ontoggle,
  }: { data: MotionData; frame: number; selected: Set<string>; ontoggle: (joint: string) => void } = $props();

  const groups = $derived([
    { label: 'Centre', joints: data.joints.filter((j) => sideOf(j) === 'centre') },
    { label: 'Left', joints: data.joints.filter((j) => sideOf(j) === 'left') },
    { label: 'Right', joints: data.joints.filter((j) => sideOf(j) === 'right') },
  ]);

  const readouts = $derived(
    [...selected].map((joint) => {
      const j = data.joints.indexOf(joint);
      return { joint, p: j >= 0 ? data.position(frame, j) : null, px: j >= 0 ? data.pixel(frame, j) : null };
    })
  );

  const mm = (v: number) => (v * 1000).toFixed(1);
</script>

<div class="joints">
  <div class="chips">
    {#each groups as group (group.label)}
      <div class="group">
        <span class="dim">{group.label}</span>
        <div class="row">
          {#each group.joints as joint (joint)}
            <button
              class="chip"
              class:on={selected.has(joint)}
              style:--side={SIDE_COLOURS[sideOf(joint)]}
              aria-pressed={selected.has(joint)}
              onclick={() => ontoggle(joint)}>{shortJointLabel(joint)}</button>
          {/each}
        </div>
      </div>
    {/each}
  </div>

  <div class="readout">
    {#if readouts.length === 0}
      <p class="dim">Select joints to see their position and trace their path in 3D.</p>
    {:else}
      <table>
        <thead>
          <tr><th></th><th>x</th><th>y</th><th>z</th></tr>
        </thead>
        <tbody>
          {#each readouts as r (r.joint)}
            <tr>
              <th scope="row" style:color={SIDE_COLOURS[sideOf(r.joint)]}>{jointLabel(r.joint)}</th>
              {#if r.p}
                <td>{mm(r.p[0])}</td><td>{mm(r.p[1])}</td><td>{mm(r.p[2])}</td>
              {:else if data.has3d}
                <td colspan="3" class="dim">Unavailable in this frame</td>
              {:else if r.px}
                <td colspan="3" class="dim">2D only: {r.px[0].toFixed(1)}, {r.px[1].toFixed(1)} px</td>
              {:else}
                <td colspan="3" class="dim">Not detected in this frame</td>
              {/if}
            </tr>
          {/each}
        </tbody>
      </table>
      {#if data.has3d}
        <p class="dim note">Millimetres from the hip midpoint. x right, y up, z toward the camera.</p>
      {/if}
    {/if}
  </div>
</div>

<style>
  .joints { display: grid; grid-template-columns: auto 1fr; gap: 2rem; padding: 1rem 1.25rem; min-height: 0; overflow: auto; }
  .chips { display: grid; gap: 0.6rem; align-content: start; }
  .group { display: grid; grid-template-columns: 3.5rem 1fr; align-items: center; font-size: var(--step--1); }
  .row { display: flex; gap: 0.35rem; flex-wrap: wrap; }
  .chip {
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: var(--step--1);
    border-color: color-mix(in srgb, var(--side) 45%, transparent);
    color: var(--silver);
  }
  .chip.on { background: var(--side); border-color: var(--side); color: var(--plate-deep); font-weight: 600; }
  .chip.on:hover { background: var(--side); }
  .readout p { margin: 0; }
  table { font-variant-numeric: tabular-nums; border-collapse: collapse; font-size: var(--step--1); }
  th, td { padding: 0.15rem 0.9rem 0.15rem 0; text-align: right; font-weight: 500; }
  thead th { color: var(--silver-dim); font-weight: 400; }
  tbody th { text-align: left; }
  td { min-width: 4.5rem; }
  td[colspan] { text-align: left; }
  .note { margin-top: 0.5rem !important; font-size: var(--step--1); }
</style>
