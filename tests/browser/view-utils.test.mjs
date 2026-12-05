import test from "node:test";
import assert from "node:assert/strict";
import { POSE_3D_EDGES, cocoDisplayPose } from "../../src/nrsfm_pose/studio/static/pose-skeleton.mjs";
import {
  sourceTransform,
  constrainTransform,
  subjectTransform,
  zoomTransform,
  panTransform,
  frameAt,
  adjacentFrameTime,
  fitDistance,
  jointMask,
} from "../../src/nrsfm_pose/studio/static/view-utils.mjs";

test("missing and synthetic joints never become visible zero-coordinate points", () => {
  const points = [[0, 0], [1, 2], [NaN, 0]];
  assert.deepEqual(jointMask(points), [true, true, false]);
  assert.deepEqual(jointMask(points, [false, true, true]), [false, true, false]);
});

test("3D head has a display-only neck stem and no 2D face crossbars", () => {
  const points = Array.from({length:17}, (_, j) => [j, j+1, j+2]);
  const before = JSON.stringify(points);
  const result = cocoDisplayPose(points);
  assert.equal(JSON.stringify(points), before);
  assert.deepEqual(result.points.slice(0,17), points);
  assert.deepEqual(result.points[17], [5.5,6.5,7.5]);
  for (const edge of [[1,2],[3,5],[4,6]])
    assert.ok(!POSE_3D_EDGES.some(([a,b]) => a===edge[0] && b===edge[1]));
  assert.ok(POSE_3D_EDGES.some(([a,b]) => a===17 && b===0));
  const mask = Array(17).fill(true);
  mask[5] = false;
  assert.equal(cocoDisplayPose(points, mask).mask[17], false);
  points[6][0] = NaN;
  assert.equal(cocoDisplayPose(points).mask[17], false);
});

test("subject framing preserves every joint with a margin", () => {
  const points = [
    [500, 200],
    [650, 800],
    [720, 350],
  ];
  const view = subjectTransform(points, 1920, 1080);
  assert.ok(view.scale > 1);
  for (const [x, y] of points) {
    assert.ok(Math.abs((x - view.x) * view.scale) < 1920 / 2);
    assert.ok(Math.abs((y - view.y) * view.scale) < 1080 / 2);
  }
});
test("empty and collapsed observations keep the complete recording", () => {
  for (const points of [
    [],
    [[NaN, 2]],
    [
      [3, 3],
      [3, 3],
    ],
  ])
    assert.deepEqual(
      subjectTransform(points, 1920, 1080),
      sourceTransform(1920, 1080),
    );
});
test("subject framing supports long motion sequences", () => {
  const view = subjectTransform(
    Array.from({ length: 200_000 }, () => [600, 400]).concat([[900, 850]]),
    1920,
    1080,
  );
  assert.ok(Number.isFinite(view.scale));
});
test("zoom keeps the pointer's image position fixed", () => {
  const original = sourceTransform(1000, 1000);
  const zoomed = zoomTransform(original, 2, 1000, 1000, [0.7, 0.4]);
  assert.equal(zoomed.x + 200 / zoomed.scale, 700);
  assert.equal(zoomed.y - 100 / zoomed.scale, 400);
});
test("zoom and pan never reveal pixels outside the source", () => {
  const view = constrainTransform({ scale: 100, x: -500, y: 2000 }, 1000, 1000);
  assert.equal(view.scale, 8);
  assert.equal(view.x, 62.5);
  assert.equal(view.y, 937.5);
  assert.deepEqual(
    zoomTransform(view, 0.001, 1000, 1000),
    sourceTransform(1000, 1000),
  );
  assert.deepEqual(
    panTransform({ scale: 2, x: 500, y: 500 }, 100, -50, 1000, 1000, 500, 500),
    { scale: 2, x: 400, y: 550 },
  );
});
test("frame lookup honors shifted and partial sequences", () => {
  const frames = [{ time: 0.2 }, { time: 0.3 }, { time: 0.4 }];
  assert.equal(frameAt(frames, 0.1, 10), null);
  assert.equal(frameAt(frames, 0.3, 10), frames[1]);
  assert.equal(frameAt(frames, 0.39, 10), frames[1]);
  assert.equal(frameAt(frames, 0.6, 10), null);
});
test("stepping uses processed timestamps rather than the video frame rate", () => {
  const frames = [{ time: 0 }, { time: 0.1 }, { time: 0.2 }];
  assert.equal(adjacentFrameTime(frames, 0.1, 1, 0, 1, 30), 0.2);
  assert.equal(adjacentFrameTime(frames, 0.19, -1, 0, 1, 30), 0.1);
  assert.equal(adjacentFrameTime(frames, 0, -1, 0, 1, 30), 0);
  assert.equal(adjacentFrameTime([], 0.1, 1, 0, 1, 10), 0.2);
});
test("3D framing fits a complete sphere in wide and portrait viewports", () => {
  for (const aspect of [0.3, 0.6, 1, 2, 4]) {
    const distance = fitDistance(2, 34, aspect);
    const vertical = (34 * Math.PI) / 180;
    const horizontal = 2 * Math.atan(Math.tan(vertical / 2) * aspect);
    assert.ok(distance * Math.sin(Math.min(vertical, horizontal) / 2) > 2);
  }
});
