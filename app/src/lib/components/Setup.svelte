<script lang="ts">
  import { onMount } from 'svelte';
  import { open } from '@tauri-apps/plugin-dialog';
  import { api, type DoctorReport, type Settings } from '$lib/api';
  import AgentSetup from './AgentSetup.svelte';

  let { onready }: { onready: () => void } = $props();

  let settings = $state<Settings | null>(null);
  let report = $state<DoctorReport | null>(null);
  let checking = $state(false);
  let downloading = $state(false);
  let failure = $state<string | null>(null);
  let modelChoice = $state('none');

  const FIXES: Record<string, string> = {
    packages: 'Choose the project folder for "Python", or type the path to a Python that has motion_tool installed.',
    device: 'The engine could not pick a compute device. Check the PyTorch installation.',
    weights: 'Download the two 2D frontend models, or set "Model cache folder" to where they already are.',
    model: 'The 3D model could not be loaded. Check the module name and its folder.',
  };

  onMount(async () => {
    settings = await api.getSettings();
    if (!settings.lifter.trim()) settings.lifter = 'none';
    modelChoice = ['none', 'debug-flat'].includes(settings.lifter) ? settings.lifter : 'custom';
    await check();
  });

  async function check() {
    if (!settings) return;
    checking = true;
    failure = null;
    try {
      await api.saveSettings(settings);
      report = await api.doctor();
    } catch (error) {
      report = null;
      failure = String(error);
    } finally {
      checking = false;
    }
  }

  async function download() {
    downloading = true;
    failure = null;
    try {
      const result = await api.downloadModels();
      if (result.event === 'error') failure = result.message ?? 'Download failed.';
    } catch (error) {
      failure = String(error);
    } finally {
      downloading = false;
      await check();
    }
  }

  async function choose(field: 'hf_home' | 'lifter_path') {
    const picked = await open({ directory: true, multiple: false });
    if (typeof picked === 'string' && settings) {
      settings[field] = picked;
      await check();
    }
  }

  // A folder, not the interpreter file: the file picker follows the environment's link to the
  // base Python, which doesn't have the engine's packages.
  async function choosePython() {
    const picked = await open({ directory: true, multiple: false });
    if (typeof picked !== 'string' || !settings) return;
    try {
      settings.python = await api.pythonFromFolder(picked);
      await check();
    } catch (error) {
      report = null;
      failure = String(error);
    }
  }

  function setModel(choice: string) {
    if (!settings) return;
    modelChoice = choice;
    if (choice !== 'custom') settings.lifter = choice;
    else if (['none', 'debug-flat'].includes(settings.lifter)) settings.lifter = '';
  }

  const detail = (value: unknown) =>
    typeof value === 'string' ? value : value && typeof value === 'object' && 'label' in value
      ? String((value as { label: string }).label) : '';
</script>

<section class="setup">
  <header>
    <h1>Set up Motion Study</h1>
    <p class="muted">The app runs a Python engine on this Mac. Nothing you process leaves the computer.</p>
  </header>

  {#if settings}
    <div class="columns">
      <form onsubmit={(e) => { e.preventDefault(); check(); }}>
        <label>
          <span>Python</span>
          <div class="row">
            <input type="text" bind:value={settings.python} spellcheck="false" />
            <button type="button" onclick={choosePython}>Choose…</button>
          </div>
          <span class="dim hint">Choose the project folder, or a Python environment folder.</span>
        </label>

        <fieldset>
          <legend>3D model</legend>
          <label class="radio"><input type="radio" name="model" checked={modelChoice === 'none'}
            onchange={() => setModel('none')} /> None yet <span class="dim">(2D joints only)</span></label>
          <label class="radio"><input type="radio" name="model" checked={modelChoice === 'debug-flat'}
            onchange={() => setModel('debug-flat')} /> Debug: flat placement <span class="dim">(tests the 3D view; not a reconstruction)</span></label>
          <label class="radio"><input type="radio" name="model" checked={modelChoice === 'custom'}
            onchange={() => setModel('custom')} /> My model</label>
          {#if modelChoice === 'custom'}
            <div class="nested">
              <label>
                <span>Module and factory</span>
                <input type="text" bind:value={settings.lifter} placeholder="my_lifter:create" spellcheck="false" />
              </label>
              <label>
                <span>Module folder</span>
                <div class="row">
                  <input type="text" bind:value={settings.lifter_path} placeholder="Folder containing the module" spellcheck="false" />
                  <button type="button" onclick={() => choose('lifter_path')}>Choose…</button>
                </div>
              </label>
            </div>
          {/if}
        </fieldset>

        <label>
          <span>Compute device</span>
          <select bind:value={settings.device}>
            <option value="auto">Automatic</option>
            <option value="mps">Apple GPU</option>
            <option value="cuda">NVIDIA GPU</option>
            <option value="cpu">CPU</option>
          </select>
        </label>

        <label>
          <span>Model cache folder <span class="dim">(optional)</span></span>
          <div class="row">
            <input type="text" bind:value={settings.hf_home} placeholder="Default Hugging Face cache" spellcheck="false" />
            <button type="button" onclick={() => choose('hf_home')}>Choose…</button>
          </div>
        </label>

        <div class="actions">
          <button type="submit" disabled={checking}>{checking ? 'Checking…' : 'Check again'}</button>
        </div>
      </form>

      <div class="status">
        <h2>Checks</h2>
        {#if failure}
          <p class="alert selectable">{failure}</p>
        {/if}
        {#if report}
          <ul>
            {#each report.checks as item (item.key)}
              <li class:ok={item.ok}>
                <span class="mark" aria-hidden="true"></span>
                <div>
                  <strong>{item.label}</strong>
                  {#if item.ok}
                    <span class="muted">{detail(item.detail)}</span>
                  {:else}
                    <span class="alert selectable">{detail(item.detail)}</span>
                    <span class="muted">{FIXES[item.key]}</span>
                    {#if item.key === 'weights'}
                      <button onclick={download} disabled={downloading}>
                        {downloading ? 'Downloading…' : 'Download models'}
                      </button>
                    {/if}
                  {/if}
                </div>
              </li>
            {/each}
          </ul>
          <p class="dim small selectable">Library: {report.library}</p>
        {:else if checking}
          <p class="muted">Checking the engine…</p>
        {/if}
        <button class="primary continue" disabled={!report?.ok} onclick={onready}>Continue</button>

        <h2>Connect an agent</h2>
        <AgentSetup />
      </div>
    </div>
  {/if}
</section>

<style>
  .setup { height: 100%; overflow: auto; padding: 2rem 3rem 3rem; }
  header { max-width: 46rem; margin-bottom: 2rem; }
  h1 { font-size: var(--step-3); font-weight: 600; letter-spacing: -0.02em; line-height: 1.1; margin: 0 0 0.5rem; }
  h2 { font-size: var(--step-1); font-weight: 600; margin: 0 0 0.75rem; }
  h2:not(:first-child) { margin-top: 2.5rem; }
  .columns { display: grid; grid-template-columns: minmax(22rem, 32rem) minmax(22rem, 1fr); gap: 4rem; }
  form { display: grid; gap: 1.25rem; align-content: start; }
  label > span, legend { display: block; font-size: var(--step--1); color: var(--silver); margin-bottom: 0.35rem; }
  fieldset { border: 0; padding: 0; margin: 0; display: grid; gap: 0.4rem; }
  .radio { display: flex; gap: 0.5rem; align-items: baseline; }
  .radio input { accent-color: var(--white); }
  .nested { display: grid; gap: 0.75rem; padding: 0.5rem 0 0 1.5rem; }
  .row { display: flex; gap: 0.5rem; }
  .actions { display: flex; gap: 0.75rem; }
  ul { list-style: none; margin: 0 0 1rem; padding: 0; display: grid; gap: 0.9rem; }
  li { display: grid; grid-template-columns: 1rem 1fr; gap: 0.75rem; align-items: start; }
  li div { display: grid; gap: 0.2rem; justify-items: start; }
  li button { margin-top: 0.4rem; }
  .mark { width: 0.6rem; height: 0.6rem; border-radius: 50%; margin-top: 0.45rem; border: 2px solid var(--alert); }
  li.ok .mark { background: var(--white); border-color: var(--white); }
  .alert { color: var(--alert); }
  .small { font-size: var(--step--1); }
  .hint { display: block; font-size: var(--step--1); margin-top: 0.35rem; }
  .continue { margin-top: 0.5rem; }
</style>
