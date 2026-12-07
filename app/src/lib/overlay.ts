/** Offline display coordinates only. Never write these back to the motion document. */
type PixelTrack = {
  t: Float64Array;
  px: Float64Array;
  frames: number;
  joints: readonly string[];
};

const MEDIAN_RADIUS_S = 0.067;
const SIGMA_S = 0.06;
const RADIUS_S = 0.15;

function median(values: number[]): number {
  values.sort((a, b) => a - b);
  const middle = Math.floor(values.length / 2);
  return values.length % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}

/** Suppress brief spikes, then soften jitter with a symmetric Gaussian window.
 * Work within contiguous detected segments; leave missing joints missing.
 * Timestamp-based windows make scrubbing deterministic and support variable frame rates.
 */
export function smoothOverlay(data: PixelTrack): Float64Array {
  const { frames, joints, t, px } = data;
  const result = new Float64Array(px);
  if (frames < 2) return result;
  const intervals = Array.from(t.slice(1), (time, i) => time - t[i]).filter((dt) => dt > 0);
  const maxGap = intervals.length ? Math.min(0.25, 3 * median(intervals)) : 0;
  const stride = joints.length * 2;
  const valid = (frame: number, joint: number) =>
    Number.isFinite(px[frame * stride + joint * 2]) &&
    Number.isFinite(px[frame * stride + joint * 2 + 1]);

  for (let joint = 0; joint < joints.length; joint++) {
    let begin = 0;
    while (begin < frames) {
      if (!valid(begin, joint)) { begin++; continue; }
      let end = begin + 1;
      while (end < frames && valid(end, joint) && t[end] > t[end - 1] && t[end] - t[end - 1] <= maxGap) end++;
      const filtered = new Float64Array((end - begin) * 2);
      let left = begin;
      let right = begin;
      for (let frame = begin; frame < end; frame++) {
        while (t[frame] - t[left] > MEDIAN_RADIUS_S) left++;
        while (right + 1 < end && t[right + 1] - t[frame] <= MEDIAN_RADIUS_S) right++;
        for (let axis = 0; axis < 2; axis++) {
          const values = [];
          for (let k = left; k <= right; k++) values.push(px[k * stride + joint * 2 + axis]);
          filtered[(frame - begin) * 2 + axis] = median(values);
        }
      }
      left = begin;
      right = begin;
      for (let frame = begin; frame < end; frame++) {
        while (t[frame] - t[left] > RADIUS_S) left++;
        while (right + 1 < end && t[right + 1] - t[frame] <= RADIUS_S) right++;
        let weightSum = 0;
        let x = 0;
        let y = 0;
        for (let k = left; k <= right; k++) {
          const weight = Math.exp(-0.5 * ((t[k] - t[frame]) / SIGMA_S) ** 2);
          weightSum += weight;
          x += weight * filtered[(k - begin) * 2];
          y += weight * filtered[(k - begin) * 2 + 1];
        }
        result[frame * stride + joint * 2] = x / weightSum;
        result[frame * stride + joint * 2 + 1] = y / weightSum;
      }
      begin = end;
    }
  }
  return result;
}
