import test from 'node:test';
import assert from 'node:assert/strict';
import { smoothOverlay } from '../src/lib/overlay.ts';

function track(points, times = points.map((_, i) => i / 30)) {
  return { t: Float64Array.from(times), px: Float64Array.from(points.flat()),
    frames: points.length, joints: ['wrist'] };
}

test('an isolated detection spike is removed without changing stored coordinates', () => {
  const points = Array.from({ length: 31 }, () => [100, 200]);
  points[15] = [900, -600];
  const data = track(points);
  const before = new Float64Array(data.px);
  const output = smoothOverlay(data);
  assert.deepEqual(data.px, before);
  for (let i = 0; i < output.length; i++) assert.ok(Math.abs(output[i] - (i % 2 ? 200 : 100)) < 1e-9);
});

test('centered smoothing preserves constant motion in the interior without a time lag', () => {
  const output = smoothOverlay(track(Array.from({ length: 61 }, (_, i) => [i * 3, 120 - i * 2])));
  for (let i = 10; i < 50; i++) {
    assert.ok(Math.abs(output[i * 2] - i * 3) < 1e-9);
    assert.ok(Math.abs(output[i * 2 + 1] - (120 - i * 2)) < 1e-9);
  }
});

test('missing detections and large time gaps do not blend independent segments', () => {
  const data = track([[0, 0], [0, 0], [NaN, NaN], [100, 100], [100, 100], [900, 900]],
    [0, 0.033, 0.066, 0.1, 0.133, 2]);
  const output = smoothOverlay(data);
  for (let i = 0; i < output.length; i++) {
    if (Number.isNaN(data.px[i])) assert.ok(Number.isNaN(output[i]));
    else assert.ok(Math.abs(output[i] - data.px[i]) < 1e-9);
  }
});

test('short tracks and variable timestamps produce deterministic finite output', () => {
  assert.deepEqual(smoothOverlay(track([[3, 5]])), new Float64Array([3, 5]));
  const data = track([[0, 4], [9, 5], [2, 6], [3, 7], [4, 8]], [0, .02, .06, .09, .13]);
  const output = smoothOverlay(data);
  assert.ok(output.every(Number.isFinite));
  assert.deepEqual(output, smoothOverlay(data));
});
