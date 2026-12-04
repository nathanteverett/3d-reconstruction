import type { MotionDoc } from './api';

export type Side = 'left' | 'right' | 'centre';

export const sideOf = (joint: string): Side =>
  joint.startsWith('left_') ? 'left' : joint.startsWith('right_') ? 'right' : 'centre';

export const SIDE_COLOURS: Record<Side, string> = {
  left: '#e0703a',
  right: '#3fb6c8',
  centre: '#f2f3ee',
};

/** An edge takes the side both ends share; mixed edges (shoulders, hips, neck) are centre. */
export const edgeSide = (a: string, b: string): Side => (sideOf(a) === sideOf(b) ? sideOf(a) : 'centre');

export const jointLabel = (joint: string) => {
  const [first, ...rest] = joint.split('_');
  if (first === 'left' || first === 'right') return `${first === 'left' ? 'Left' : 'Right'} ${rest.join(' ')}`;
  return joint.charAt(0).toUpperCase() + joint.slice(1).replace(/_/g, ' ');
};

export const shortJointLabel = (joint: string) => joint.replace(/^(left|right)_/, '').replace(/_/g, ' ');

/** Flat, typed-array view of a motion document for per-frame drawing. */
export class MotionData {
  readonly t: Float64Array;
  readonly joints: string[];
  readonly edges: [number, number][];
  readonly edgeNames: [string, string][];
  readonly frames: number;
  /** frames * joints * 3, NaN where unavailable */
  readonly pos: Float64Array;
  /** frames * joints * 2, NaN where unavailable */
  readonly px: Float64Array;
  readonly imageSize: [number, number];
  readonly has3d: boolean;
  readonly has2d: boolean;

  constructor(readonly doc: MotionDoc) {
    this.t = Float64Array.from(doc.t);
    this.frames = doc.t.length;
    this.joints = doc.skeleton.joints;
    this.edgeNames = doc.skeleton.edges;
    const index = new Map(this.joints.map((j, i) => [j, i]));
    this.edges = doc.skeleton.edges.map(([a, b]) => [index.get(a)!, index.get(b)!]);
    this.imageSize = doc.clip.image_size;
    const J = this.joints.length;
    this.pos = new Float64Array(this.frames * J * 3).fill(NaN);
    this.px = new Float64Array(this.frames * J * 2).fill(NaN);
    let any3d = false;
    let any2d = false;
    this.joints.forEach((joint, j) => {
      (doc.position[joint] ?? []).forEach((row, f) => {
        if (!row) return;
        this.pos.set(row, (f * J + j) * 3);
        any3d = true;
      });
      (doc.image_2d?.[joint] ?? []).forEach((row, f) => {
        if (!row) return;
        this.px.set(row, (f * J + j) * 2);
        any2d = true;
      });
    });
    this.has3d = any3d;
    this.has2d = any2d;
  }

  get duration() {
    return this.frames ? this.t[this.frames - 1] : 0;
  }

  /** Frame shown by the video at time `seconds`: the last frame whose timestamp is <= seconds. */
  frameAt(seconds: number): number {
    let lo = 0;
    let hi = this.frames - 1;
    if (seconds <= this.t[0]) return 0;
    if (seconds >= this.t[hi]) return hi;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.t[mid] <= seconds + 1e-6) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  /** Frame nearest to `seconds` (for moments an agent cites). */
  nearestFrame(seconds: number): number {
    const f = this.frameAt(seconds);
    if (f + 1 < this.frames && Math.abs(this.t[f + 1] - seconds) < Math.abs(this.t[f] - seconds)) return f + 1;
    return f;
  }

  position(frame: number, joint: number): [number, number, number] | null {
    const o = (frame * this.joints.length + joint) * 3;
    const x = this.pos[o];
    return Number.isNaN(x) ? null : [x, this.pos[o + 1], this.pos[o + 2]];
  }

  pixel(frame: number, joint: number): [number, number] | null {
    const o = (frame * this.joints.length + joint) * 2;
    const x = this.px[o];
    return Number.isNaN(x) ? null : [x, this.px[o + 1]];
  }
}

export const formatSeconds = (s: number, digits = 2) => `${s.toFixed(digits)} s`;

export const formatDuration = (s: number) => {
  if (s < 60) return `${s.toFixed(1)} s`;
  const m = Math.floor(s / 60);
  return `${m} min ${Math.round(s - m * 60)} s`;
};

export const formatWait = (s: number | null | undefined) => {
  if (s == null || !Number.isFinite(s)) return 'Estimating time left';
  if (s < 50) return 'Less than a minute left';
  const minutes = Math.round(s / 60);
  return minutes <= 1 ? 'About a minute left' : `About ${minutes} minutes left`;
};
