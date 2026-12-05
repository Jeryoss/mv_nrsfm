// COCO17 observations remain unchanged; index 17 exists only for drawing.
export const DISPLAY_NECK = 17;
export const POSE_3D_EDGES = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [17, 0], [5, 17], [17, 6],
  [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
];

export function jointMask(points, mask) {
  return points.map((point, index) =>
    Boolean(point?.every(Number.isFinite) && (!mask || mask[index])),
  );
}

export function cocoDisplayPose(points, mask) {
  if (points.length !== 17 || points.some((point) => point.length !== 3))
    throw new Error("3D display requires COCO17 coordinates");
  const valid = jointMask(points, mask);
  const neckValid = valid[5] && valid[6];
  const neck = neckValid
    ? points[5].map((value, axis) => (value + points[6][axis]) / 2)
    : [0, 0, 0];
  return { points: [...points, neck], mask: [...valid, neckValid] };
}
