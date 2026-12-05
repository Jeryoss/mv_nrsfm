export const POSE_EDGES = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [1, 2],
  [3, 5],
  [4, 6],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

export { jointMask } from "./pose-skeleton.mjs";

export const clamp = (value, minimum, maximum) =>
  Math.max(minimum, Math.min(value, maximum));

export function sourceTransform(width, height) {
  return { scale: 1, x: width / 2, y: height / 2 };
}

export function constrainTransform(transform, width, height) {
  const scale = clamp(transform.scale, 1, 8);
  return {
    scale,
    x: clamp(transform.x, width / (2 * scale), width - width / (2 * scale)),
    y: clamp(transform.y, height / (2 * scale), height - height / (2 * scale)),
  };
}

export function subjectTransform(points, width, height) {
  const finite = (points || []).filter(
    (point) => point.length === 2 && point.every(Number.isFinite),
  );
  if (finite.length < 2) return sourceTransform(width, height);
  let left = Infinity,
    right = -Infinity,
    top = Infinity,
    bottom = -Infinity;
  for (const [x, y] of finite) {
    left = Math.min(left, x);
    right = Math.max(right, x);
    top = Math.min(top, y);
    bottom = Math.max(bottom, y);
  }
  if (Math.max(right - left, bottom - top) < 1e-6)
    return sourceTransform(width, height);
  return constrainTransform(
    {
      scale: Math.min(
        width / Math.max((right - left) * 1.35, 1),
        height / Math.max((bottom - top) * 1.35, 1),
      ),
      x: (left + right) / 2,
      y: (top + bottom) / 2,
    },
    width,
    height,
  );
}

export function zoomTransform(
  transform,
  factor,
  width,
  height,
  anchor = [0.5, 0.5],
) {
  const scale = clamp(transform.scale * factor, 1, 8);
  return constrainTransform(
    {
      scale,
      x:
        transform.x +
        (anchor[0] - 0.5) * width * (1 / transform.scale - 1 / scale),
      y:
        transform.y +
        (anchor[1] - 0.5) * height * (1 / transform.scale - 1 / scale),
    },
    width,
    height,
  );
}

export function panTransform(
  transform,
  dx,
  dy,
  width,
  height,
  clientWidth,
  clientHeight,
) {
  return constrainTransform(
    {
      scale: transform.scale,
      x:
        transform.x - (dx * width) / Math.max(clientWidth, 1) / transform.scale,
      y:
        transform.y -
        (dy * height) / Math.max(clientHeight, 1) / transform.scale,
    },
    width,
    height,
  );
}

export function frameAt(frames, time, fps) {
  if (
    !frames.length ||
    time < frames[0].time - 1e-6 ||
    time > frames.at(-1).time + 1 / fps
  )
    return null;
  let low = 0,
    high = frames.length - 1;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (frames[middle].time <= time + 1e-6) low = middle;
    else high = middle - 1;
  }
  return frames[low];
}

export function adjacentFrameTime(frames, time, direction, start, end, fps) {
  const next =
    direction > 0
      ? frames.find((frame) => frame.time > time + 1e-6)
      : frames.findLast((frame) => frame.time < time - 1e-6);
  return clamp(
    next?.time ??
      (frames.length ? (direction > 0 ? end : start) : time + direction / fps),
    start,
    end,
  );
}

export function fitDistance(radius, fovDegrees, aspect) {
  const vertical = (fovDegrees * Math.PI) / 180;
  const horizontal =
    2 * Math.atan(Math.tan(vertical / 2) * Math.max(aspect, 0.01));
  return (
    (Math.max(radius, 0.1) * 1.2) / Math.sin(Math.min(vertical, horizontal) / 2)
  );
}
