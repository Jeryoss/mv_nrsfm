import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { fitDistance, jointMask } from "./view-utils.mjs";
import { DISPLAY_NECK, POSE_3D_EDGES, cocoDisplayPose } from "./pose-skeleton.mjs";

const directions = {
  perspective: [1.1, 0.3, 2.7],
  front: [0, 0, 1],
  side: [1, 0, 0],
  top: [0, 1, 0.0001],
};

export class PoseViewer {
  constructor(container, onPresetChange) {
    this.container = container;
    this.onPresetChange = onPresetChange;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#15191c");
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.01, 100);
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.domElement.setAttribute(
      "aria-label",
      "Interactive reconstructed 3D skeleton",
    );
    this.renderer.domElement.dataset.validPose = "false";
    Object.assign(this.renderer.domElement.dataset, {
      grid: "true",
      orbit: "false",
      trails: "false",
    });
    container.prepend(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.09;
    this.controls.minDistance = 0.2;
    this.controls.maxDistance = 80;
    this.controls.autoRotateSpeed = 1.1;
    this.controls.addEventListener("start", () => {
      this.manuallyPositioned = true;
      this.preset = "perspective";
      this.onPresetChange?.(this.preset);
    });
    this.scene.add(new THREE.HemisphereLight(0xe4f2ff, 0x506058, 2.6));
    const light = new THREE.DirectionalLight(0xffffff, 2.6);
    light.position.set(3, 6, 4);
    this.scene.add(light);
    this.grid = new THREE.GridHelper(12, 36, 0x40504c, 0x28332f);
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.42;
    this.scene.add(this.grid);
    this.pred = this.makeSkeleton(false);
    this.reference = this.makeSkeleton(true);
    this.trailGroup = new THREE.Group();
    this.scene.add(this.trailGroup);
    this.trails = [9, 10, 15, 16].map((joint, index) => {
      const line = new THREE.Line(
        new THREE.BufferGeometry(),
        new THREE.LineBasicMaterial({
          color: index % 2 ? 0xb3e5a4 : 0x79cbd2,
          transparent: true,
          opacity: 0.5,
          depthWrite: false,
        }),
      );
      this.trailGroup.add(line);
      return { joint, line };
    });
    this.trailGroup.visible = false;
    this.preset = "perspective";
    this.bounds = new THREE.Box3();
    this.frames = [];
    this.seenFrames = 0;
    this.manuallyPositioned = false;
    this.fitted = false;
    this.latest = null;
    this.referenceAligned = false;
    this.variant = "original";
    this.showReference = true;
    this.camera.position.set(2, 1.2, 4);
    this.controls.update();
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
  }

  makeSkeleton(reference) {
    const group = new THREE.Group();
    this.scene.add(group);
    const jointGeometry = new THREE.SphereGeometry(
      reference ? 0.018 : 0.029,
      16,
      12,
    );
    const boneGeometry = new THREE.CylinderGeometry(1, 1, 1, 12);
    const joints = Array.from({ length: DISPLAY_NECK + 1 }, () => {
      const mesh = new THREE.Mesh(
        jointGeometry,
        new THREE.MeshStandardMaterial({
          color: reference ? 0xa1a5ad : 0xeaf4ee,
          roughness: 0.4,
          transparent: reference,
          opacity: reference ? 0.65 : 1,
          depthWrite: !reference,
        }),
      );
      group.add(mesh);
      return mesh;
    });
    const bones = POSE_3D_EDGES.map(([, b]) => {
      let color = 0xd8e5dd;
      if ([5, 7, 9, 11, 13, 15].includes(b)) color = 0x79cbd2;
      if ([6, 8, 10, 12, 14, 16].includes(b)) color = 0xb3e5a4;
      const mesh = new THREE.Mesh(
        boneGeometry,
        new THREE.MeshStandardMaterial({
          color: reference ? 0x9c9fa9 : color,
          roughness: 0.46,
          transparent: reference,
          opacity: reference ? 0.6 : 1,
          depthWrite: !reference,
        }),
      );
      group.add(mesh);
      return mesh;
    });
    group.visible = false;
    return { group, joints, bones, reference };
  }

  updateSkeleton(skeleton, points, mask) {
    skeleton.group.visible = Boolean(points);
    if (!points) return;
    const display = cocoDisplayPose(points, mask);
    const visible = display.mask;
    display.points.forEach((point, index) => {
      skeleton.joints[index].visible = visible[index];
      if (visible[index]) skeleton.joints[index].position.set(...point);
    });
    const up = new THREE.Vector3(0, 1, 0);
    POSE_3D_EDGES.forEach(([a, b], index) => {
      const mesh = skeleton.bones[index];
      mesh.visible = visible[a] && visible[b];
      if (!mesh.visible) return;
      const first = new THREE.Vector3(...display.points[a]),
        last = new THREE.Vector3(...display.points[b]);
      const direction = last.clone().sub(first);
      const length = direction.length();
      mesh.visible = length > 1e-6;
      if (mesh.visible) {
        mesh.position.copy(first.add(last).multiplyScalar(0.5));
        mesh.quaternion.setFromUnitVectors(up, direction.normalize());
        const radius = skeleton.reference ? 0.008 : 0.017;
        mesh.scale.set(radius, length, radius);
      }
    });
  }

  setFrames(frames) {
    this.frames = frames;
    if (frames.length < this.seenFrames) {
      this.bounds.makeEmpty();
      this.seenFrames = 0;
    }
    let changed = false;
    // Grow one motion-wide bound as results arrive, rather than framing each pose.
    for (let index = this.seenFrames; index < frames.length; index++) {
      const frame = frames[index];
      if (!frame.valid) continue;
      const display = this.coordinates(frame);
      if (!display) continue;
      for (const [points, mask] of [
        [display.pose],
        [display.reference || [], display.reference_mask],
      ]) {
        const visible = jointMask(points, mask);
        points.forEach((point, index) => {
          if (visible[index])
            this.bounds.expandByPoint(new THREE.Vector3(...point));
        });
      }
      changed = true;
    }
    this.seenFrames = frames.length;
    if (changed && !this.manuallyPositioned)
      this.fit(
        this.fitted
          ? undefined
          : new THREE.Vector3(...directions[this.preset]).normalize(),
      );
  }

  coordinates(frame) {
    const result = this.variant === "optimized" ? frame.optimized : frame;
    return this.referenceAligned ? result?.reference_space : result;
  }

  setVariant(variant) {
    if (this.variant === variant) return;
    this.variant = variant;
    this.rebuildBounds();
  }

  rebuildBounds() {
    this.bounds.makeEmpty();
    this.seenFrames = 0;
    this.fitted = false;
    this.manuallyPositioned = false;
    this.lastTrailIndex = null;
    this.setFrames(this.frames);
    if (this.latest) this.show(this.latest, this.showReference);
    this.render();
  }

  setReferenceAligned(enabled) {
    if (this.referenceAligned === enabled) return;
    this.referenceAligned = enabled;
    this.container.querySelector("#coordinateLabel").textContent = enabled
      ? "GT ALIGNED / m"
      : "NORMALIZED 3D";
    this.container.querySelector("#floorLabel").textContent = enabled
      ? "Floor: reference ankles"
      : "Relative grid";
    this.rebuildBounds();
  }

  show(frame, showReference = true) {
    if (!frame?.valid) return;
    const display = this.coordinates(frame);
    if (!display) {
      this.clear();
      return;
    }
    this.latest = frame;
    this.showReference = showReference;
    this.updateSkeleton(this.pred, display.pose);
    this.updateSkeleton(
      this.reference,
      showReference ? display.reference : null,
      display.reference_mask,
    );
    this.renderer.domElement.dataset.referenceVisible = String(
      Boolean(showReference && display.reference),
    );
    this.renderer.domElement.dataset.coordinateSpace = this.referenceAligned
      ? "ground-truth"
      : "relative";
    this.container.querySelector("#coordinateLabel").textContent = this
      .referenceAligned
      ? "GT ALIGNED / m"
      : "NORMALIZED 3D";
    const floor = this.container.querySelector("#floorLabel");
    floor.textContent = this.referenceAligned
      ? "Floor: reference ankles"
      : "Relative grid";
    floor.title = this.referenceAligned
      ? `Display floor estimated from reference ankles; up axis ${display.up_axis} (${display.up_source}). Not a measured room floor.`
      : "Uncalibrated display grid";
    this.renderer.domElement.dataset.validPose = "true";
    this.renderer.domElement.dataset.resultVariant = this.variant;
    this.renderer.domElement.dataset.joints = "17";
    this.renderer.domElement.dataset.referenceJoints = String(
      this.reference.group.visible
        ? this.reference.joints.slice(0, 17).filter((joint) => joint.visible).length
        : 0,
    );
    this.renderer.domElement.dataset.skeleton = "coco17-neck-display";
    this.container.querySelector("#poseEmpty").hidden = true;
    if (!this.fitted) {
      for (const point of display.pose)
        this.bounds.expandByPoint(new THREE.Vector3(...point));
      this.fit();
    }
    if (this.lastTrailIndex !== frame.index) {
      this.lastTrailIndex = frame.index;
      const history = this.frames
        .slice(Math.max(0, frame.index - 19), frame.index + 1)
        .filter((item) => item.valid && this.coordinates(item));
      for (const { joint, line } of this.trails) {
        line.geometry.dispose();
        line.geometry = new THREE.BufferGeometry().setFromPoints(
          history.map(
            (item) => new THREE.Vector3(...this.coordinates(item).pose[joint]),
          ),
        );
        line.visible = history.length > 1;
      }
    }
  }

  fit(direction) {
    if (this.bounds.isEmpty()) return;
    const sphere = this.bounds.getBoundingSphere(new THREE.Sphere());
    const ray =
      direction ||
      new THREE.Vector3()
        .subVectors(this.camera.position, this.controls.target)
        .normalize();
    const distance = fitDistance(
      sphere.radius,
      this.camera.fov,
      this.camera.aspect,
    );
    this.controls.target.copy(sphere.center);
    this.camera.position.copy(sphere.center).add(ray.multiplyScalar(distance));
    this.grid.position.set(
      sphere.center.x,
      this.referenceAligned ? 0 : this.bounds.min.y - 0.08,
      sphere.center.z,
    );
    this.renderer.domElement.dataset.floorY = String(this.grid.position.y);
    this.controls.minDistance = Math.max(sphere.radius * 0.25, 0.1);
    this.controls.maxDistance = Math.max(distance * 6, 20);
    this.camera.far = Math.max(distance * 12, 100);
    this.camera.updateProjectionMatrix();
    this.fitted = true;
    this.controls.update();
    this.render();
  }

  setPreset(preset) {
    this.preset = preset;
    this.manuallyPositioned = false;
    this.camera.up.set(...(preset === "top" ? [0, 0, -1] : [0, 1, 0]));
    this.fit(new THREE.Vector3(...directions[preset]).normalize());
    this.onPresetChange?.(preset);
  }

  reset() {
    this.manuallyPositioned = false;
    this.fit(new THREE.Vector3(...directions[this.preset]).normalize());
  }

  zoom(factor) {
    this.manuallyPositioned = true;
    const direction = this.camera.position.clone().sub(this.controls.target);
    const distance = THREE.MathUtils.clamp(
      direction.length() * factor,
      this.controls.minDistance,
      this.controls.maxDistance,
    );
    this.camera.position
      .copy(this.controls.target)
      .add(direction.normalize().multiplyScalar(distance));
    this.controls.update();
    this.render();
  }

  setOption(name, enabled) {
    if (name === "orbit") this.controls.autoRotate = enabled;
    if (name === "grid") this.grid.visible = enabled;
    if (name === "trails") this.trailGroup.visible = enabled;
    this.renderer.domElement.dataset[name] = String(enabled);
    this.render();
  }

  clear(reset = false) {
    this.pred.group.visible = false;
    this.reference.group.visible = false;
    this.trails.forEach(({ line }) => (line.visible = false));
    this.latest = null;
    this.lastTrailIndex = null;
    this.renderer.domElement.dataset.validPose = "false";
    this.renderer.domElement.dataset.referenceVisible = "false";
    this.renderer.domElement.dataset.referenceJoints = "0";
    this.container.querySelector("#poseEmpty").hidden = false;
    if (reset) {
      this.bounds.makeEmpty();
      this.frames = [];
      this.seenFrames = 0;
      this.fitted = false;
      this.manuallyPositioned = false;
      this.lastTrailIndex = null;
    }
  }

  resize() {
    const { width, height } = this.container.getBoundingClientRect();
    if (!width || !height) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    if (this.fitted) this.fit();
    this.render();
  }

  render() {
    if (!this.container.clientWidth || !this.container.clientHeight) return;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.renderer.domElement.dataset.cameraPosition = this.camera.position
      .toArray()
      .map((value) => value.toFixed(3))
      .join(",");
    const inverse = this.camera.quaternion.clone().invert();
    for (const [index, axis] of ["x", "y", "z"].entries()) {
      const vector = new THREE.Vector3()
        .setComponent(index, 1)
        .applyQuaternion(inverse);
      const button = this.container.querySelector(`[data-axis="${axis}"]`);
      if (button) {
        button.style.transform = `translate(${vector.x * 23}px,${-vector.y * 23}px)`;
        button.style.zIndex = String(Math.round(vector.z * 10) + 12);
        button.style.opacity = vector.z < -0.1 ? "0.55" : "1";
      }
    }
  }
}
