<script lang="ts">
  import { tick } from 'svelte';
  import AgentPicker from './AgentPicker.svelte';
  import { initialAgents, type ChatAgent } from '$lib/chatAgents';
  import { api } from '$lib/api';
  import { renderMarkdown } from '$lib/markdown';

  let { clipId, clipTitle, time }: { clipId: string | null; clipTitle: string; time: number } = $props();
  type Conversation = { messages: { user: boolean; text: string }[]; threadId: string | null; draft: string; error: string };
  const emptyChat = (): Conversation => ({ messages: [], threadId: null, draft: '', error: '' });
  let agent = $state<ChatAgent>(initialAgents[0]);
  let sessions = $state<Record<string, Conversation>>({ codex: emptyChat() });
  let chat = $derived(sessions[agent.id]);
  function selectAgent(next: ChatAgent) {
    if (!Object.hasOwn(sessions, next.id)) sessions[next.id] = emptyChat();
    agent = next;
  }
  let busy = $state(false);
  let canStop = $state(false);
  let status = $state('');
  let log: HTMLDivElement;
  let input: HTMLTextAreaElement;

  async function scrollToLatest() {
    await tick();
    log.scrollTop = log.scrollHeight;
  }

  async function send() {
    const message = chat.draft.trim();
    if (busy || !message) return;
    chat.messages.push({ user: true, text: message });
    chat.draft = '';
    chat.error = '';
    busy = true;
    canStop = false;
    status = `Starting ${agent.name}…`;
    void scrollToLatest();
    try {
      const reply = await api.sendChat({ agent: $state.snapshot(agent), message, threadId: chat.threadId, clipId, time }, (update) => {
        status = update;
        canStop = true;
      });
      chat.threadId = reply.threadId;
      chat.messages.push({ user: false, text: reply.text });
    } catch (e) {
      chat.error = String(e);
      if (!chat.draft) chat.draft = message;
    } finally {
      busy = false;
      canStop = false;
      status = '';
      void scrollToLatest();
    }
  }

  async function stop() {
    canStop = false;
    try { await api.stopChat(); }
    catch (e) { chat.error = String(e); canStop = busy; }
  }

  function newChat() {
    sessions[agent.id] = emptyChat();
    input.focus();
  }
</script>

<aside aria-labelledby="chat-heading">
  <header>
    <h2 id="chat-heading">Motion chat</h2>
    {#if chat.messages.length}
      <button class="quiet" disabled={busy} onclick={newChat}>New chat</button>
    {/if}
  </header>
  <AgentPicker disabled={busy} onselect={selectAgent} />
  <div class="transcript" bind:this={log} role="log" aria-label="Conversation">
    {#if !chat.messages.length}
      <p class="empty muted">Ask {agent.name} {clipId ? 'about this clip or a moment on the timeline.' : 'about the clips in your library.'}</p>
    {/if}
    {#each chat.messages as message, i (i)}
      <article class:user={message.user}>
        <span class="speaker">{message.user ? 'You' : agent.name}</span>
        {#if message.user}
          <p class="selectable">{message.text}</p>
        {:else}
          <div class="reply selectable">{@html renderMarkdown(message.text)}</div>
        {/if}
      </article>
    {/each}
    {#if chat.error}<p class="error selectable" role="alert">{chat.error}</p>{/if}
  </div>
  <form onsubmit={(e) => { e.preventDefault(); void send(); }}>
    {#if busy}<p class="status muted" role="status">{status}</p>{/if}
    <p class="context dim">{clipId ? `${clipTitle || 'Open clip'} · ${time.toFixed(2)} s` : 'Motion Study library'}</p>
    <textarea aria-label="Message {agent.name}" placeholder="Message {agent.name}…" rows="3" bind:this={input} bind:value={chat.draft}
      onkeydown={(e) => {
        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); void send(); }
      }}></textarea>
    <div class="actions">
      {#if busy}
        <button type="button" disabled={!canStop} onclick={stop}>Stop reply</button>
      {:else}
        <button class="primary" disabled={!chat.draft.trim()}>Send</button>
      {/if}
    </div>
  </form>
</aside>

<style>
  aside { height: 100%; display: grid; grid-template-rows: auto auto minmax(0, 1fr) auto; border-left: 1px solid var(--rule-strong); background: var(--plate-deep); }
  header { min-height: 3.25rem; padding: 0.5rem 1rem; display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid var(--rule); }
  h2 { margin: 0; font-size: var(--step-1); font-weight: 600; }
  header button, .context, .status, .speaker { font-size: var(--step--1); }
  .transcript { overflow-y: auto; padding: 1rem; }
  p { margin: 0; }
  article { margin: 0 0 1.25rem; }
  article.user { background: var(--plate-raised); border-radius: 8px; padding: 0.7rem 0.85rem; }
  .speaker { color: var(--silver); font-weight: 600; }
  article p, .error, .status { white-space: pre-wrap; overflow-wrap: anywhere; margin-top: 0.35rem; }
  .error { color: var(--alert); }
  .reply { margin-top: 0.4rem; line-height: 1.55; overflow-wrap: anywhere; }
  .reply :global(p), .reply :global(ul), .reply :global(ol),
  .reply :global(blockquote), .reply :global(pre), .reply :global(.md-table) { margin: 0.65rem 0; }
  .reply :global(:is(h1, h2, h3, h4, h5, h6)) { margin: 1rem 0 0.35rem; font-weight: 650; line-height: 1.25; }
  .reply :global(h1) { font-size: 1.22rem; }
  .reply :global(h2) { font-size: 1.12rem; }
  .reply :global(:is(h3, h4, h5, h6)) { font-size: 1rem; }
  .reply :global(ul), .reply :global(ol) { padding-inline-start: 1.55rem; }
  .reply :global(li + li) { margin-top: 0.26rem; }
  .reply :global(li > :is(ul, ol, p)) { margin-block: 0.25rem; }
  .reply :global(blockquote) { padding-inline-start: 0.75rem; border-inline-start: 3px solid var(--rule-strong); color: var(--silver); }
  .reply :global(hr) { margin: 1rem 0; border: 0; border-top: 1px solid var(--rule-strong); }
  .reply :global(strong) { font-weight: 650; }
  .reply :global(a) { color: var(--white); text-decoration: underline; text-underline-offset: 0.17em; }
  .reply :global(code) { font: 0.88em/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; }
  .reply :global(:not(pre) > code) { padding: 0.08em 0.28em; background: var(--plate-raised); border-radius: 3px; }
  .reply :global(pre), .reply :global(.md-table) { overflow-x: auto; border: 1px solid var(--rule); border-radius: 5px; }
  .reply :global(pre) { padding: 0.7rem; background: var(--plate); line-height: 1.45; }
  .reply :global(pre code) { white-space: pre; overflow-wrap: normal; }
  .reply :global(table) { width: 100%; border-collapse: collapse; font-size: var(--step--1); font-variant-numeric: tabular-nums; }
  .reply :global(th), .reply :global(td) { padding: 0.35rem 0.55rem; vertical-align: top; text-align: start; overflow-wrap: normal; }
  .reply :global(th) { font-weight: 600; background: var(--plate-raised); }
  .reply :global(td) { border-top: 1px solid var(--rule); }
  .reply :global(> :first-child) { margin-top: 0; }
  .reply :global(> :last-child) { margin-bottom: 0; }
  form { display: grid; gap: 0.5rem; padding: 0.85rem 1rem 1rem; border-top: 1px solid var(--rule); }
  .context { white-space: nowrap; text-overflow: ellipsis; overflow: hidden; }
  textarea { resize: vertical; min-height: 3.5rem; max-height: 24vh; border: 1px solid var(--rule-strong); border-radius: 6px; padding: 0.65rem; font: inherit; color: var(--white); background: var(--plate); user-select: text; -webkit-user-select: text; }
  .actions { display: flex; justify-content: flex-end; }
  .status { max-height: 5rem; overflow: auto; }
</style>
