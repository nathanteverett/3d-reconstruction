/**
 * Serializes seeks onto an HTMLVideoElement so scrubbing, frame stepping, and
 * agent moment jumps never drop seeks before metadata loads or starve the
 * decoder with overlapping `currentTime` writes while `video.seeking` is true.
 */

export interface SeekableVideo {
  currentTime: number;
  readonly duration: number;
  readonly readyState: number;
  readonly seeking: boolean;
  readonly paused: boolean;
  load(): void;
  addEventListener(type: string, listener: EventListener): void;
  removeEventListener(type: string, listener: EventListener): void;
}

export interface VideoSeekController {
  attach(video: SeekableVideo): () => void;
  seek(targetTime: number): void;
  prepareForPlay(): void;
  isBusy(): boolean;
  destroy(): void;
}

const POSITION_EPSILON = 1e-4;
const LANDING_TOLERANCE = 2e-3;
const DEFAULT_WATCHDOG_MS = 250;
const MAX_SEEK_RETRIES = 3;
const MAX_ERROR_RELOADS = 2;

export function createVideoSeekController(options: { watchdogMs?: number } = {}): VideoSeekController {
  const watchdogMs = options.watchdogMs ?? DEFAULT_WATCHDOG_MS;

  let video: SeekableVideo | null = null;
  let pendingTarget: number | null = null;
  let inFlightTarget: number | null = null;
  let watchdog: ReturnType<typeof setTimeout> | null = null;
  let retries = 0;
  let errorReloads = 0;

  function clearWatchdog() {
    if (watchdog !== null) {
      clearTimeout(watchdog);
      watchdog = null;
    }
  }

  function clampTarget(v: SeekableVideo, target: number): number {
    const safe = Math.max(0, Number.isFinite(target) ? target : 0);
    if (Number.isFinite(v.duration) && v.duration > 0) {
      return Math.min(safe, Math.max(0, v.duration - POSITION_EPSILON));
    }
    return safe;
  }

  function armWatchdog() {
    clearWatchdog();
    watchdog = setTimeout(onWatchdog, watchdogMs);
  }

  function issueSeek(v: SeekableVideo, target: number) {
    inFlightTarget = target;
    armWatchdog();
    v.currentTime = target;
  }

  function flush() {
    if (!video || pendingTarget === null) return;
    if (video.readyState < 1) return;

    if (inFlightTarget !== null || video.seeking) {
      if (watchdog === null) armWatchdog();
      return;
    }

    const target = clampTarget(video, pendingTarget);
    if (Math.abs(video.currentTime - target) < POSITION_EPSILON) {
      pendingTarget = null;
      retries = 0;
      clearWatchdog();
      return;
    }

    issueSeek(video, target);
  }

  function onWatchdog() {
    watchdog = null;
    if (!video || pendingTarget === null) {
      inFlightTarget = null;
      return;
    }
    inFlightTarget = null;
    if (video.readyState < 1) return;

    const target = clampTarget(video, pendingTarget);
    if (Math.abs(video.currentTime - target) < POSITION_EPSILON && !video.seeking && video.readyState >= 2) {
      pendingTarget = null;
      retries = 0;
      return;
    }

    if (retries < MAX_SEEK_RETRIES) {
      retries += 1;
      issueSeek(video, target);
    } else {
      pendingTarget = null;
      retries = 0;
    }
  }

  function onSeeked() {
    clearWatchdog();
    const expected = inFlightTarget;
    inFlightTarget = null;
    if (!video || pendingTarget === null) return;

    const wanted = clampTarget(video, pendingTarget);
    // Another seek arrived while this one was in flight: immediately jump to the latest target.
    if (expected !== null && Math.abs(wanted - expected) > POSITION_EPSILON) {
      retries = 0;
      flush();
      return;
    }

    // If WebKit landed away from the requested position (e.g. stale/cancelled seek), retry.
    if (Math.abs(video.currentTime - wanted) > LANDING_TOLERANCE && retries < MAX_SEEK_RETRIES) {
      retries += 1;
      flush();
      return;
    }

    pendingTarget = null;
    retries = 0;
  }

  function onReady() {
    errorReloads = 0;
    if (pendingTarget !== null) flush();
  }

  function onPlay() {
    clearWatchdog();
    inFlightTarget = null;
    pendingTarget = null;
    retries = 0;
  }

  function onError() {
    clearWatchdog();
    inFlightTarget = null;
    if (!video || errorReloads >= MAX_ERROR_RELOADS) return;
    errorReloads += 1;
    if (pendingTarget === null && Number.isFinite(video.currentTime)) {
      pendingTarget = video.currentTime;
    }
    video.load();
  }

  return {
    attach(el: SeekableVideo) {
      video = el;
      errorReloads = 0;
      inFlightTarget = null;
      clearWatchdog();

      el.addEventListener('loadedmetadata', onReady);
      el.addEventListener('loadeddata', onReady);
      el.addEventListener('canplay', onReady);
      el.addEventListener('seeked', onSeeked);
      el.addEventListener('play', onPlay);
      el.addEventListener('error', onError);

      if (pendingTarget !== null && el.readyState >= 1) flush();

      return () => {
        el.removeEventListener('loadedmetadata', onReady);
        el.removeEventListener('loadeddata', onReady);
        el.removeEventListener('canplay', onReady);
        el.removeEventListener('seeked', onSeeked);
        el.removeEventListener('play', onPlay);
        el.removeEventListener('error', onError);
        if (video === el) {
          video = null;
          inFlightTarget = null;
          clearWatchdog();
        }
      };
    },

    seek(targetTime: number) {
      pendingTarget = Math.max(0, Number.isFinite(targetTime) ? targetTime : 0);
      retries = 0;
      flush();
    },

    prepareForPlay() {
      clearWatchdog();
      if (video && pendingTarget !== null && video.readyState >= 1) {
        const target = clampTarget(video, pendingTarget);
        if (Math.abs(video.currentTime - target) > POSITION_EPSILON) {
          video.currentTime = target;
        }
      }
      pendingTarget = null;
      inFlightTarget = null;
      retries = 0;
    },

    isBusy() {
      return pendingTarget !== null || inFlightTarget !== null || Boolean(video?.seeking);
    },

    destroy() {
      clearWatchdog();
      video = null;
      pendingTarget = null;
      inFlightTarget = null;
      retries = 0;
    },
  };
}
