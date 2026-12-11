import test from 'node:test';
import assert from 'node:assert/strict';
import { createVideoSeekController } from '../src/lib/videoSync.ts';

class FakeVideo {
  #currentTime = 0;
  duration = Number.NaN;
  readyState = 0;
  seeking = false;
  paused = true;
  writes = [];
  loads = 0;
  #listeners = new Map();

  get currentTime() {
    return this.#currentTime;
  }

  set currentTime(value) {
    this.writes.push(value);
    this.#currentTime = value;
    this.seeking = true;
  }

  load() {
    this.loads += 1;
    this.readyState = 0;
    this.seeking = false;
    this.#currentTime = 0;
  }

  addEventListener(type, fn) {
    if (!this.#listeners.has(type)) this.#listeners.set(type, new Set());
    this.#listeners.get(type).add(fn);
  }

  removeEventListener(type, fn) {
    this.#listeners.get(type)?.delete(fn);
  }

  emit(type) {
    for (const fn of [...(this.#listeners.get(type) ?? [])]) fn({ type });
  }

  finishSeek(landedAt = this.#currentTime) {
    this.#currentTime = landedAt;
    this.seeking = false;
    this.emit('seeked');
  }
}

test('seeks issued before attachment or metadata load are applied once metadata arrives', () => {
  const sync = createVideoSeekController({ watchdogMs: 50 });
  const video = new FakeVideo();

  // Agent opens a clip and seeks before the video element mounts.
  sync.seek(1.85);
  assert.equal(sync.isBusy(), true);

  const detach = sync.attach(video);
  // Still HAVE_NOTHING (readyState 0): do not drop the seek by writing too early.
  assert.deepEqual(video.writes, []);

  video.duration = 3.2;
  video.readyState = 1;
  video.emit('loadedmetadata');
  assert.deepEqual(video.writes, [1.85]);

  video.finishSeek();
  assert.equal(sync.isBusy(), false);
  detach();
  sync.destroy();
});

test('overlapping seeks while scrubbing are coalesced so only the latest target runs next', () => {
  const sync = createVideoSeekController({ watchdogMs: 500 });
  const video = new FakeVideo();
  video.duration = 10;
  video.readyState = 4;
  const detach = sync.attach(video);

  sync.seek(1.0);
  sync.seek(2.0);
  sync.seek(3.0);
  sync.seek(4.25);

  // Only the first seek went out while the decoder was busy.
  assert.deepEqual(video.writes, [1.0]);
  assert.equal(sync.isBusy(), true);

  // When the first seek settles, the latest target is dispatched immediately.
  video.finishSeek();
  assert.deepEqual(video.writes, [1.0, 4.25]);
  assert.equal(sync.isBusy(), true);

  video.finishSeek();
  assert.equal(sync.isBusy(), false);
  detach();
  sync.destroy();
});

test('targets at or past video duration are clamped inside the clip', () => {
  const sync = createVideoSeekController({ watchdogMs: 500 });
  const video = new FakeVideo();
  video.duration = 2.4;
  video.readyState = 4;
  const detach = sync.attach(video);

  sync.seek(2.5);
  assert.equal(video.writes.length, 1);
  assert.ok(video.writes[0] < 2.4 && video.writes[0] > 2.399);

  video.finishSeek();
  detach();
  sync.destroy();
});

test('stalled seek without a seeked event is retried by the watchdog', async () => {
  const sync = createVideoSeekController({ watchdogMs: 20 });
  const video = new FakeVideo();
  video.duration = 5;
  video.readyState = 4;
  const detach = sync.attach(video);

  sync.seek(1.2);
  sync.seek(2.7);
  assert.deepEqual(video.writes, [1.2]);

  await new Promise((r) => setTimeout(r, 35));
  assert.deepEqual(video.writes, [1.2, 2.7]);

  video.finishSeek();
  assert.equal(sync.isBusy(), false);
  detach();
  sync.destroy();
});

test('transient media error reloads and restores the pending seek target', () => {
  const sync = createVideoSeekController({ watchdogMs: 500 });
  const video = new FakeVideo();
  video.duration = 5;
  video.readyState = 4;
  const detach = sync.attach(video);

  sync.seek(2.1);
  assert.deepEqual(video.writes, [2.1]);

  video.emit('error');
  assert.equal(video.loads, 1);

  video.duration = 5;
  video.readyState = 1;
  video.emit('loadedmetadata');
  assert.deepEqual(video.writes, [2.1, 2.1]);

  video.finishSeek();
  assert.equal(sync.isBusy(), false);
  detach();
  sync.destroy();
});

test('prepareForPlay flushes a queued seek immediately before playback starts', () => {
  const sync = createVideoSeekController({ watchdogMs: 500 });
  const video = new FakeVideo();
  video.duration = 5;
  video.readyState = 4;
  const detach = sync.attach(video);

  sync.seek(1.0);
  sync.seek(3.5);
  assert.deepEqual(video.writes, [1.0]);

  sync.prepareForPlay();
  assert.deepEqual(video.writes, [1.0, 3.5]);
  assert.equal(video.currentTime, 3.5);
  video.seeking = false;
  assert.equal(sync.isBusy(), false);
  detach();
  sync.destroy();
});
