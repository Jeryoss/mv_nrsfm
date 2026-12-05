import { PoseViewer } from "./pose-viewer.js?v=head-neck-1";
import { clock, createPlaybackController } from "./playback-controller.mjs";
import { createProcessingController } from "./processing-controller.mjs";
import { createSessionMedia } from "./session-controller.mjs";
import {
  orderedModels,
  selectedModel,
  initialSelection,
  taskPresentation,
} from "./studio-state.mjs";
import {
  POSE_EDGES,
  jointMask,
  clamp,
  sourceTransform,
  subjectTransform,
  zoomTransform,
  panTransform,
  frameAt,
} from "./view-utils.mjs";

const $ = (id) => document.getElementById(id);
const edges = POSE_EDGES;
const colors = [
  "#a0dfbc",
  "#7cb4cf",
  "#e5b67c",
  "#b8a4d1",
  "#df9d92",
  "#d4ce8b",
];
const state = {
  config: null,
  session: null,
  mode: "multiview",
  selected: [0],
  offsets: [],
  frames: [],
  job: null,
  playing: false,
  time: 0,
  start: 0,
  duration: 0,
  speed: 1,
  overlay: true,
  videos: [],
  media: [],
  surfaces: [],
  rgbSurfaces: [],
  lastTick: performance.now(),
  loading: false,
  layout: "compare",
  focusCamera: null,
  subjectZoom: false,
  transforms: [],
  loop: false,
  sampleFps: 15,
  optimization: {},
  metrics: {},
  variant: "original",
  variantChosen: false,
  operation: null,
  task: null,
  startedAt: null,
  elapsedTimer: null,
  cancelling: false,
};
const escape = (text) =>
  String(text).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const icons = () => window.lucide?.createIcons();

async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let error;
    try {
      error = (await response.json()).detail;
    } catch {
      error = response.statusText;
    }
    const failure = new Error(
      typeof error === "string" ? error : JSON.stringify(error),
    );
    failure.status = response.status;
    throw failure;
  }
  return response.json();
}
function notify(message, error = false) {
  $("toast").textContent = message;
  $("toast").classList.toggle("error", error);
  $("toast").hidden = false;
  clearTimeout(notify.timer);
  notify.timer = setTimeout(
    () => ($("toast").hidden = true),
    error ? 9000 : 3500,
  );
}
const post = (url, body) =>
  api(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
let viewer;
try {
  viewer = new PoseViewer(
    $("poseViewport"),
    (preset) => ($("viewPreset").value = preset),
  );
} catch (error) {
  notify(`3D viewer unavailable: ${error.message}`, true);
  viewer = {
    render() {},
    clear() {},
    show() {},
    reset() {},
    setFrames() {},
    setPreset() {},
    setOption() {},
    zoom() {},
    setReferenceAligned() {},
    setVariant() {},
  };
}

const playback = createPlaybackController({
  state,
  element: $,
  draw: drawCurrent,
  icons,
});
const { setPlaying, seek, updateRange: updatePlaybackRange } = playback;
const sessionMedia = createSessionMedia({
  container: $("cameraGrid"),
  colors,
  escape,
  onFrame: drawCurrent,
  onMetadata: () => seek(state.time, true),
  onError: (message) => notify(message, true),
});
const processing = createProcessingController({
  request: api,
  onTask: acceptTask,
  onReconnect: (task) => renderTask(task, true),
  onUnavailable: (task) => {
    busy(false);
    state.cancelling = false;
    renderTask({
      ...task,
      status: "failed",
      phase: "failed",
      message: "Processing session is no longer available",
    });
    updateModels();
  },
});

function updateModels() {
  const previous = $("modelSelect").value;
  const models = orderedModels(state.config.models);
  $("modelSelect").innerHTML =
    models
      .map(
        (m) =>
          `<option value="${escape(m.id)}" title="${escape(m.label)}">Trained on ${m.trained_views} view${m.trained_views === 1 ? "" : "s"}${models.filter((other) => other.trained_views === m.trained_views).length > 1 ? ` / ${escape(m.label)}` : ""}</option>`,
      )
      .join("") || '<option value="">No checkpoint installed</option>';
  $("modelSelect").value = selectedModel(models, previous, state.selected.length);
  const initialization = models.find(
    (model) => model.id === $("modelSelect").value,
  );
  $("selectedCount").textContent = `${state.selected.length} selected`;
  const hasTimeRange = updatePlaybackRange();
  $("runButton").disabled =
    !state.session ||
    !hasTimeRange ||
    !initialization ||
    (state.mode === "single"
      ? state.selected.length !== 1
      : state.selected.length < 2);
  if (state.selected.length > 6) $("runButton").disabled = true;
  $("fitButton").disabled =
    !state.session ||
    !initialization ||
    !hasTimeRange ||
    state.selected.length > 6 ||
    (state.mode === "single"
      ? state.selected.length !== 1
      : state.selected.length < 2);
  $("fitEpochs").disabled = state.loading || $("fitButton").disabled;
  $("runSelected").disabled = $("runButton").disabled;
  $("selectionSummary").textContent = models.length
    ? `${state.selected.length} / ${state.session?.views.length || 0} selected`
    : "No checkpoint installed";
  $("selectionSummary").classList.toggle("unavailable", !models.length);
  $("selectionSummary").title = models.length
    ? state.selected
        .map((index) => state.session?.views[index]?.name)
        .filter(Boolean)
        .join(", ")
    : "No checkpoint is registered";
  if (!state.task) {
    $("fitStatus").textContent = initialization
      ? "Not started"
      : "Checkpoint unavailable";
    $("taskPanel").hidden = false;
    $("taskPanel").dataset.active = "false";
    $("taskTitle").textContent = initialization
      ? "Ready"
      : "Checkpoint unavailable";
    $("taskDetail").textContent = initialization
      ? `${state.selected.length} camera${state.selected.length === 1 ? "" : "s"} selected`
      : "No checkpoint registered";
    $("taskStages").hidden = true;
  }
}
function invalidate() {
  processing.reset();
  state.frames = [];
  state.job = null;
  state.optimization = {};
  state.metrics = {};
  state.variant = "original";
  state.variantChosen = false;
  state.task = null;
  state.operation = null;
  state.cancelling = false;
  clearInterval(state.elapsedTimer);
  viewer.setVariant("original");
  viewer.clear(true);
  state.rgbSurfaces.forEach((cache) => (cache.frame = null));
  $("frameNumber").disabled = true;
  $("frameNumber").value = 1;
  $("frameTotal").textContent = "/ 0";
  $("viewportFrame").textContent = "-- / --";
  $("jobStatus").textContent = "Ready";
  $("progress").value = 0;
  $("progressText").textContent = "";
  $("exportButton").disabled = true;
  for (const id of ["fpsMetric", "latencyMetric", "errorMetric"])
    $(id).innerHTML = "--";
  $("frameStatus").textContent = "0 frames";
  $("modelStatus").textContent = "No model loaded";
  $("resultBar").hidden = true;
  $("fitStatus").textContent = "Not started";
  $("fitLoss").textContent = "";
  $("fitLoss").dataset.initialLoss = "";
  $("fitLoss").dataset.finalLoss = "";
  $("taskPanel").hidden = true;
  $("taskPanel").dataset.state = "ready";
  $("taskSymbol").dataset.icon = "circle";
  $("taskSymbol").innerHTML = '<i data-lucide="circle"></i>';
  $("taskElapsed").textContent = "0:00";
  $("taskEpochs").textContent = "";
  $("taskPercent").textContent = "0%";
  $("taskProgress").value = 0;
  $("stopJob").hidden = true;
  $("fittedResult").disabled = true;
  $("processingLabel").textContent = "Processing";
  for (const [id, active] of [
    ["originalResult", true],
    ["fittedResult", false],
  ]) {
    $(id).classList.toggle("active", active);
    $(id).setAttribute("aria-pressed", String(active));
  }
  updateReferenceControls();
}
function updateReferenceControls() {
  const available = state.frames.some((frame) => frame.reference_space);
  const hasTruth = state.frames.some((frame) => frame.reference);
  $("referenceToggle").disabled = !hasTruth;
  $("alignReference").disabled = !available;
  $("referenceControl").title = hasTruth
    ? "Ground-truth comparison overlay"
    : "No ground truth available";
}

function selectView(index, checked) {
  if (state.loading) return;
  if (
    checked &&
    state.selected.length >= 6 &&
    !state.selected.includes(index)
  ) {
    renderViewList();
    notify("Select up to six reconstruction cameras");
    return;
  }
  setPlaying(false);
  state.selected = checked
    ? [...new Set([...state.selected, index])].sort((a, b) => a - b)
    : state.selected.filter((view) => view !== index);
  state.mode = state.selected.length === 1 ? "single" : "multiview";
  invalidate();
  renderViewList();
  updateModels();
}
function renderViewList() {
  const session = state.session;
  $("viewList").innerHTML = session.views
    .map(
      (view, index) =>
        `<div class="view-row"><input type="checkbox" id="viewCheck${index}" data-view="${index}" aria-label="Use ${escape(view.name)}" ${state.selected.includes(index) ? "checked" : ""}><label for="viewCheck${index}"><span class="view-color" style="background:${colors[index % colors.length]}"></span>${escape(view.name)}</label><input type="number" data-offset="${index}" value="${Math.round(state.offsets[index] * 1000)}" step="10" aria-label="${escape(view.name)} offset in milliseconds" title="Offset (ms)"></div>`,
    )
    .join("");
  document
    .querySelectorAll("[data-view]")
    .forEach((input) =>
      input.addEventListener("change", () =>
        selectView(Number(input.dataset.view), input.checked),
      ),
    );
  document.querySelectorAll("[data-offset]").forEach((input) =>
    input.addEventListener("change", () => {
      state.offsets[Number(input.dataset.offset)] =
        (Number(input.value) || 0) / 1000;
      invalidate();
      updateModels();
      seek(state.time, true);
    }),
  );
  highlightViews();
}
function highlightViews() {
  document.querySelectorAll(".camera-tile").forEach((tile, index) => {
    const selected = state.selected.includes(index);
    tile.classList.toggle("selected", selected);
    const checkbox = tile.querySelector("[data-use-view]");
    checkbox.checked = selected;
    checkbox.disabled = state.loading;
  });
}

function setLayout(layout) {
  state.layout = layout;
  $("panes").dataset.layout = layout;
  document.querySelectorAll("[data-layout]").forEach((button) => {
    if (button.tagName !== "BUTTON") return;
    const active = button.dataset.layout === layout;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
}

function focusCamera(index) {
  state.focusCamera = state.focusCamera === index ? null : index;
  $("cameraGrid").classList.toggle("focus", state.focusCamera !== null);
  $("cameraGridButton").classList.toggle("active", state.focusCamera === null);
  $("cameraGridButton").setAttribute(
    "aria-pressed",
    String(state.focusCamera === null),
  );
  document.querySelectorAll(".camera-tile").forEach((tile, i) => {
    tile.classList.toggle("featured", i === state.focusCamera);
    const button = tile.querySelector("[data-focus]");
    button.setAttribute("aria-pressed", String(i === state.focusCamera));
    button.title =
      i === state.focusCamera
        ? "Return to camera grid"
        : `Focus ${state.session.views[i].name}`;
  });
  fitCameraGrid();
}

function setSubjectZoom(enabled) {
  state.subjectZoom = enabled;
  $("subjectZoomButton").classList.toggle("active", enabled);
  $("subjectZoomButton").setAttribute("aria-pressed", String(enabled));
  state.transforms =
    state.session?.views.map((view, index) =>
      enabled
        ? subjectTransform(
            state.frames.flatMap((frame) => {
              const points = frame.keypoints[index] || [];
              const visible = jointMask(points, frame.keypoint_mask?.[index]);
              return points.filter((_, joint) => visible[joint]);
            }),
            view.width,
            view.height,
          )
        : sourceTransform(view.width, view.height),
    ) || [];
  drawCurrent();
}

function bindCameraInteractions() {
  document
    .querySelectorAll("[data-use-view]")
    .forEach((input) =>
      input.addEventListener("change", () =>
        selectView(Number(input.dataset.useView), input.checked),
      ),
    );
  document
    .querySelectorAll("[data-focus]")
    .forEach((button) =>
      button.addEventListener("click", () =>
        focusCamera(Number(button.dataset.focus)),
      ),
    );
  state.surfaces.forEach((canvas, index) => {
    const view = state.session.views[index];
    let drag = null;
    canvas.addEventListener("dblclick", () => focusCamera(index));
    canvas.addEventListener(
      "wheel",
      (event) => {
        if (
          !event.ctrlKey &&
          state.transforms[index].scale === 1 &&
          event.deltaY > 0
        )
          return;
        event.preventDefault();
        const rect = canvas.getBoundingClientRect();
        state.transforms[index] = zoomTransform(
          state.transforms[index],
          Math.exp(-event.deltaY * 0.002),
          view.width,
          view.height,
          [
            (event.clientX - rect.left) / rect.width,
            (event.clientY - rect.top) / rect.height,
          ],
        );
        state.subjectZoom = false;
        $("subjectZoomButton").classList.remove("active");
        $("subjectZoomButton").setAttribute("aria-pressed", "false");
        drawCurrent();
      },
      { passive: false },
    );
    canvas.addEventListener("pointerdown", (event) => {
      if (state.transforms[index].scale <= 1 || event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      drag = { x: event.clientX, y: event.clientY };
      canvas.classList.add("dragging");
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!drag) return;
      const rect = canvas.getBoundingClientRect();
      state.transforms[index] = panTransform(
        state.transforms[index],
        event.clientX - drag.x,
        event.clientY - drag.y,
        view.width,
        view.height,
        rect.width,
        rect.height,
      );
      drag = { x: event.clientX, y: event.clientY };
      state.subjectZoom = false;
      $("subjectZoomButton").classList.remove("active");
      $("subjectZoomButton").setAttribute("aria-pressed", "false");
      drawCurrent();
    });
    for (const event of ["pointerup", "pointercancel", "lostpointercapture"])
      canvas.addEventListener(event, () => {
        drag = null;
        canvas.classList.remove("dragging");
      });
  });
}

function fitCameraGrid() {
  const grid = $("cameraGrid");
  const tiles = [...grid.querySelectorAll(".camera-tile")];
  for (const tile of tiles) {
    tile.style.maxWidth = "";
    tile.style.marginInline = "";
  }
  if (!state.session || window.innerWidth <= 1100 || !grid.clientHeight) return;
  if (tiles.length === 1) {
    const view = state.session.views[0];
    tiles[0].style.maxWidth = `${(Math.max(80, grid.clientHeight - 80) * view.width) / view.height}px`;
    tiles[0].style.marginInline = "auto";
  } else if (tiles.length === 3 && state.layout === "compare") {
    const featured =
      tiles.find((tile) => tile.classList.contains("featured")) || tiles[0];
    const others = tiles.filter((tile) => tile !== featured);
    const styles = getComputedStyle(grid);
    const padding =
      parseFloat(styles.paddingTop) + parseFloat(styles.paddingBottom);
    const remaining =
      grid.clientHeight -
      padding -
      parseFloat(styles.rowGap) -
      Math.max(...others.map((tile) => tile.getBoundingClientRect().height));
    const surface = featured
      .querySelector(".camera-surface")
      .getBoundingClientRect();
    const chrome = featured.getBoundingClientRect().height - surface.height;
    const view = state.session.views[Number(featured.dataset.camera)];
    featured.style.maxWidth = `${Math.max(150, ((remaining - chrome) * view.width) / view.height + 2)}px`;
    featured.style.marginInline = "auto";
  }
}
new ResizeObserver(fitCameraGrid).observe($("cameraGrid"));

async function openSession(meta, autoRun = false) {
  setPlaying(false);
  invalidate();
  state.session = meta;
  $("sampleSelect").value = meta.sample_id || "";
  $("sampleSelect").title = meta.title;
  if (meta.sample_id) {
    try {
      localStorage.setItem("nrsfm.sample", meta.sample_id);
    } catch {}
  }
  $("alignReference").checked = true;
  viewer.setReferenceAligned(false);
  state.time = 0;
  state.start = 0;
  state.duration = meta.duration;
  state.offsets = meta.views.map((v) => v.offset || 0);
  Object.assign(
    state,
    initialSelection(meta.views.length),
  );
  state.focusCamera = null;
  state.subjectZoom = false;
  state.sampleFps = Math.min(15, meta.fps);
  state.transforms = meta.views.map((view) =>
    sourceTransform(view.width, view.height),
  );
  $("subjectZoomButton").classList.remove("active");
  $("subjectZoomButton").setAttribute("aria-pressed", "false");
  $("cameraGridButton").classList.add("active");
  $("cameraGridButton").setAttribute("aria-pressed", "true");
  $("cameraGrid").classList.remove("focus");
  $("cameraGrid").dataset.count = meta.views.length;
  $("sessionTitle").textContent = meta.title;
  $("sessionSource").textContent = meta.source;
  $("recordingInfo").textContent =
    `${meta.views.length} ${meta.views.length === 1 ? "view" : "views"} / ${meta.fps.toFixed(0)} fps / ${meta.temporal === false ? "Independent test frame" : clock(meta.duration)}`;
  $("dataKind").textContent = meta.source.includes("Human3.6M")
    ? "Human3.6M"
    : "Single person";
  $("viewCount").textContent = meta.views.length;
  $("observationKind").textContent = meta.input_kind || "RGB recordings";
  $("timeRange").textContent = `${clock(0)} - ${clock(meta.duration)}`;
  $("sampleFps").value = Math.min(15, meta.fps);
  $("timeline").max = meta.duration || 1;
  $("timeline").disabled = !meta.duration;
  $("durationLabel").textContent = clock(meta.duration);
  $("playButton").disabled = !meta.duration;
  $("inputSource").querySelector('[value="keypoints"]').disabled =
    !meta.archive;
  $("inputSource").querySelector('[value="rgb"]').disabled = meta.views.some(
    (v) => v.kind === "keypoints",
  );
  $("inputSource").value = meta.archive ? "keypoints" : "rgb";
  updateReferenceControls();
  $("cameraGrid").classList.toggle("single", meta.views.length === 1);
  Object.assign(state, sessionMedia.mount(meta));
  bindCameraInteractions();
  fitCameraGrid();
  renderViewList();
  updateModels();
  seek(0, true);
  icons();
  if (autoRun && !$("runSelected").disabled) await reconstruct(false);
}

function currentFrame() {
  return frameAt(state.frames, state.time, state.sampleFps);
}
function drawCurrent() {
  const frame = currentFrame();
  const active = state.variant === "optimized" ? frame?.optimized : frame;
  viewer.setReferenceAligned(
    Boolean(active?.reference_space && $("alignReference").checked),
  );
  if (frame?.valid) viewer.show(frame, $("referenceToggle").checked);
  else viewer.clear();
  const index = frame ? state.frames.indexOf(frame) + 1 : 0;
  $("viewportFrame").textContent =
    `${String(index).padStart(2, "0")} / ${String(state.frames.length).padStart(2, "0")}`;
  if (document.activeElement !== $("frameNumber"))
    $("frameNumber").value = index || 1;
  state.surfaces.forEach((canvas, camera) => {
    const ctx = canvas.getContext("2d");
    const media = state.media[camera],
      cache = state.rgbSurfaces[camera];
    const mediaReady =
      media &&
      (media.tagName === "VIDEO"
        ? media.readyState >= 2 && !media.seeking
        : media.complete && media.naturalWidth > 0);
    if (mediaReady) {
      cache.canvas
        .getContext("2d")
        .drawImage(media, 0, 0, canvas.width, canvas.height);
      cache.ready = true;
      cache.frame =
        media.tagName === "VIDEO"
          ? frameAt(
              state.frames,
              media.currentTime - state.offsets[camera],
              state.sampleFps,
            )
          : frame;
    }
    canvas.dataset.mediaReady = String(Boolean(mediaReady));
    canvas.dataset.overlayJoints = "0";
    const transform = state.transforms[camera];
    canvas.dataset.zoom = transform.scale.toFixed(2);
    canvas.dataset.viewCenter = `${transform.x.toFixed(1)},${transform.y.toFixed(1)}`;
    canvas.classList.toggle("zoomed", transform.scale > 1.01);
    const zoom = document.querySelector(`[data-zoom="${camera}"]`);
    if (zoom) zoom.textContent = `${transform.scale.toFixed(1)}x`;
    ctx.fillStyle = "#0b0e10";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.save();
    ctx.translate(canvas.width / 2, canvas.height / 2);
    ctx.scale(transform.scale, transform.scale);
    ctx.translate(-transform.x, -transform.y);
    if (cache.ready) ctx.drawImage(cache.canvas, 0, 0);
    const observed = media ? cache.frame : frame;
    const points = observed?.keypoints[camera];
    if (state.overlay && points) {
      const visible = jointMask(points, observed?.keypoint_mask?.[camera]);
      ctx.strokeStyle = colors[camera % colors.length];
      ctx.lineWidth =
        Math.max(2, canvas.width / 250) / Math.sqrt(transform.scale);
      ctx.lineCap = "round";
      for (const [a, b] of edges) {
        if (!visible[a] || !visible[b]) continue;
        ctx.beginPath();
        ctx.moveTo(...points[a]);
        ctx.lineTo(...points[b]);
        ctx.stroke();
      }
      ctx.fillStyle = "#effff4";
      for (const [index, point] of points.entries()) {
        if (!visible[index]) continue;
        ctx.beginPath();
        ctx.arc(
          ...point,
          Math.max(2, canvas.width / 190) / Math.sqrt(transform.scale),
          0,
          Math.PI * 2,
        );
        ctx.fill();
      }
      canvas.dataset.overlayJoints = String(visible.filter(Boolean).length);
    }
    ctx.restore();
  });
}
function busy(value) {
  state.loading = value;
  $("configFields").disabled = value;
  $("deviceSelect").disabled = value;
  $("sampleSelect").disabled = value;
  $("openButton").disabled = value;
  $("runSelected").disabled = value;
  $("fitEpochs").disabled = value;
  $("fitButton").disabled = value;
  $("fitButton").innerHTML =
    state.operation === "fit" && value
      ? '<i data-lucide="loader-circle"></i><span>Fitting</span>'
      : '<i data-lucide="play"></i><span>Fit 2D landmarks</span>';
  $("runSelected").innerHTML =
    `<i data-lucide="${value ? "square" : "play"}"></i>`;
  $("runSelected").title = value
    ? "Cancel reconstruction"
    : "Reconstruct selected views";
  $("runSelected").setAttribute("aria-label", $("runSelected").title);
  highlightViews();
  $("runButton").innerHTML =
    `<i data-lucide="${value ? "square" : "play"}"></i><span>${value ? "Cancel" : "Reconstruct"}</span>`;
  $("runButton").disabled = false;
  icons();
  if (!value) clearInterval(state.elapsedTimer);
}
function renderElapsed() {
  const seconds =
    state.loading && state.startedAt != null
      ? (performance.now() - state.startedAt) / 1000
      : state.task?.elapsed_seconds || 0;
  $("taskElapsed").textContent =
    `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}
function renderTask(task, reconnecting = false) {
  state.task = task;
  const view = taskPresentation(task, {
    reconnecting,
    stopping: state.cancelling,
  });
  $("taskPanel").hidden = false;
  $("taskPanel").dataset.active = String(view.active);
  $("taskPanel").dataset.state = reconnecting ? "reconnecting" : task.status;
  $("taskPanel").dataset.phase = view.phase;
  $("taskPanel").setAttribute("aria-busy", String(view.active));
  $("taskTitle").textContent = view.title;
  const symbol = state.cancelling
    ? "loader-circle"
    : reconnecting
      ? "wifi-off"
      : view.active
        ? "loader-circle"
        : task.status === "complete"
          ? "circle-check"
          : task.status === "failed"
            ? "triangle-alert"
            : "square";
  if ($("taskSymbol").dataset.icon !== symbol) {
    $("taskSymbol").dataset.icon = symbol;
    $("taskSymbol").innerHTML = `<i data-lucide="${symbol}"></i>`;
    icons();
  }
  $("taskDetail").textContent = reconnecting
    ? "Waiting for the processing connection"
    : view.detail;
  $("taskStages").hidden = !view.fitting;
  document.querySelectorAll("[data-stage]").forEach((element, index) => {
    element.classList.toggle("active", index === view.stage && view.active);
    element.classList.toggle(
      "done",
      index < view.stage || task.status === "complete",
    );
    if (index === view.stage && view.active)
      element.setAttribute("aria-current", "step");
    else element.removeAttribute("aria-current");
  });
  $("taskEpochs").textContent = view.fitting ? `Epochs ${view.epochs}` : "";
  $("fitLoss").dataset.initialLoss = view.initialLoss ?? "";
  $("fitLoss").dataset.finalLoss = view.finalLoss ?? "";
  $("fitLoss").textContent =
    view.initialLoss != null && view.finalLoss != null
      ? `2D loss ${view.initialLoss.toFixed(3)} -> ${view.finalLoss.toFixed(3)}`
      : "";
  $("taskPercent").textContent = `${Math.round((task.progress || 0) * 100)}%`;
  if (task.status === "starting" || task.status === "queued")
    $("taskProgress").removeAttribute("value");
  else $("taskProgress").value = task.progress || 0;
  $("stopJob").hidden = !view.active;
  $("stopJob").disabled = !state.job || state.cancelling;
  $("fitStatus").textContent = view.fitting ? view.title : "Not started";
  renderElapsed();
}
async function cancelJob() {
  if (!state.job || !state.loading || state.cancelling) return;
  state.cancelling = true;
  renderTask(state.task);
  try {
    await post(`/api/jobs/${state.job}/cancel`, {});
  } catch (error) {
    state.cancelling = false;
    renderTask(state.task);
    notify(`Could not stop processing: ${error.message}`, true);
  }
}
async function reconstruct(optimize = false) {
  if (state.loading) {
    await cancelJob();
    return;
  }
  if (!state.session) return;
  if (optimize && !$("fitEpochs").reportValidity()) return;
  if (optimize ? $("fitButton").disabled : $("runSelected").disabled) return;
  invalidate();
  state.operation = optimize ? "fit" : "infer";
  state.startedAt = performance.now();
  busy(true);
  renderTask({
    status: "starting",
    phase: "starting",
    message: optimize
      ? "Starting offline 2D fitting"
      : "Starting reconstruction",
    options: { optimize, fit_epochs: Number($("fitEpochs").value) },
  });
  state.elapsedTimer = setInterval(renderElapsed, 250);
  $("jobStatus").textContent = "Starting";
  $("observationKind").textContent =
    $("inputSource").value === "rgb"
      ? "RTMPose / RGB"
      : state.session.input_kind || "Saved keypoints";
  try {
    const options = {
      mode: state.mode,
      model: $("modelSelect").value,
      device: $("deviceSelect").value,
      source: $("inputSource").value,
      views: state.selected,
      offsets: state.offsets,
      fps: Number($("sampleFps").value),
      max_frames: Number($("maxFrames").value),
      confidence: Number($("confidence").value),
      smooth: $("smooth").checked,
      start: 0,
      optimize,
      fit_epochs: optimize ? Number($("fitEpochs").value) : 100,
    };
    const task = await post(`/api/sessions/${state.session.id}/infer`, options);
    state.job = task.id;
    $("resultBar").dataset.jobId = task.id;
    $("runSelected").disabled = false;
    $("resultBar").hidden = !options.optimize;
    $("jobStatus").textContent = "Loading model";
    renderTask(task);
    processing.start(task);
  } catch (error) {
    busy(false);
    updateModels();
    notify(error.message, true);
    $("jobStatus").textContent = "Failed";
    renderTask({
      status: "failed",
      phase: "failed",
      message: error.message,
      options: { optimize },
      elapsed_seconds: (performance.now() - state.startedAt) / 1000,
    });
  }
}
function acceptTask(task) {
  state.frames.push(...task.frames);
  for (const frame of task.optimized_frames || []) {
    if (state.frames[frame.index]) state.frames[frame.index].optimized = frame;
  }
  state.optimization = task.optimization || {};
  state.metrics = task.metrics;
  $("fittedResult").disabled = state.optimization.status !== "complete";
  renderTask(task);
  updateReferenceControls();
  state.sampleFps = task.metrics.sample_fps || state.sampleFps;
  viewer.setFrames(state.frames);
  $("frameNumber").disabled = !state.frames.length;
  $("frameNumber").max = Math.max(state.frames.length, 1);
  $("frameTotal").textContent = `/ ${state.frames.length}`;
  $("progress").value = task.progress;
  $("progressText").textContent = `${Math.round(task.progress * 100)}%`;
  $("jobStatus").textContent = task.message;
  const m = task.metrics;
  if (m.frames) {
    renderMetrics();
    $("modelStatus").textContent = m.model;
    $("frameStatus").textContent = `${m.valid_frames} / ${m.frames} valid frames`;
  }
  drawCurrent();
  if (["complete", "failed", "cancelled"].includes(task.status)) {
    busy(false);
    state.cancelling = false;
    renderTask(task);
    updateModels();
    $("exportButton").disabled = !state.frames.some((f) => f.valid);
    if (state.subjectZoom) setSubjectZoom(true);
    if (
      task.status === "complete" &&
      state.optimization.status === "complete" &&
      !state.variantChosen
    )
      setVariant("optimized", false);
    if (task.status === "failed") notify(task.message, true);
  }
}

function renderMetrics() {
  const m = state.metrics;
  if (!m.frames) return;
  const fitted = state.variant === "optimized";
  const active = fitted ? state.optimization : m;
  $("processingLabel").textContent = fitted ? "Offline fit" : "Processing";
  $("fpsMetric").innerHTML = fitted
    ? `${active.seconds.toFixed(1)}<small> s</small>`
    : `${m.processing_fps.toFixed(0)}<small> fps</small>`;
  $("latencyMetric").innerHTML =
    `${active.mean_ms.toFixed(1)} / ${active.p95_ms.toFixed(1)}<small> ms</small>`;
  $("errorMetric").innerHTML =
    active.pmpjpe_mm == null
      ? "--"
      : `${active.pmpjpe_mm.toFixed(1)}<small> mm</small>`;
}

function setVariant(variant, chosen = true) {
  if (variant === "optimized" && state.optimization.status !== "complete")
    return;
  state.variant = variant;
  if (chosen) state.variantChosen = true;
  for (const [id, active] of [
    ["originalResult", variant === "original"],
    ["fittedResult", variant === "optimized"],
  ]) {
    $(id).classList.toggle("active", active);
    $(id).setAttribute("aria-pressed", String(active));
  }
  viewer.setVariant(variant);
  renderMetrics();
  drawCurrent();
}

$("runSelected").addEventListener("click", () => reconstruct(false));
$("runButton").addEventListener("click", () => reconstruct(false));
$("fitButton").addEventListener("click", () => reconstruct(true));
$("stopJob").addEventListener("click", cancelJob);
$("originalResult").addEventListener("click", () => setVariant("original"));
$("fittedResult").addEventListener("click", () => setVariant("optimized"));
$("openButton").addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", async (event) => {
  if (!event.target.files.length) return;
  const body = new FormData();
  for (const file of event.target.files) body.append("files", file);
  $("jobStatus").textContent = "Importing";
  $("openButton").disabled = true;
  try {
    await openSession(
      await api("/api/sessions/upload", { method: "POST", body }),
    );
    notify("Recordings loaded");
  } catch (error) {
    notify(error.message, true);
  } finally {
    $("openButton").disabled = false;
    event.target.value = "";
  }
});
$("sampleSelect").addEventListener("change", async (event) => {
  if (!event.target.value) {
    event.target.value = state.session?.sample_id || "";
    return;
  }
  $("jobStatus").textContent = "Opening sample";
  try {
    await openSession(
      await post(`/api/samples/${event.target.value}`, {}),
      true,
    );
  } catch (error) {
    $("jobStatus").textContent = "Failed";
    notify(error.message, true);
  }
  $("sampleSelect").value = state.session?.sample_id || "";
});
$("confidence").addEventListener("input", () => {
  $("confidenceValue").textContent = Number($("confidence").value).toFixed(2);
});
for (const id of [
  "modelSelect",
  "inputSource",
  "sampleFps",
  "maxFrames",
  "confidence",
  "smooth",
  "deviceSelect",
])
  $(id).addEventListener("change", () => {
    if (!state.loading) {
      invalidate();
      updateModels();
    }
  });
$("playButton").addEventListener("click", () => {
  if (!state.session) return;
  if (state.time >= state.duration) seek(state.start, true);
  setPlaying(!state.playing);
});
$("startButton").addEventListener("click", () => {
  setPlaying(false);
  seek(state.start, true);
});
$("prevButton").addEventListener("click", () => {
  playback.step(-1);
});
$("nextButton").addEventListener("click", () => {
  playback.step(1);
});
$("timeline").addEventListener("input", (event) => {
  setPlaying(false);
  seek(Number(event.target.value), true);
});
$("speed").addEventListener("change", (event) => {
  playback.setSpeed(Number(event.target.value));
});
$("overlayButton").addEventListener("click", () => {
  state.overlay = !state.overlay;
  $("overlayButton").classList.toggle("active", state.overlay);
  $("overlayButton").setAttribute("aria-pressed", String(state.overlay));
  drawCurrent();
});
$("referenceToggle").addEventListener("change", drawCurrent);
$("alignReference").addEventListener("change", drawCurrent);
$("resetView").addEventListener("click", () => viewer.reset());
$("viewPreset").addEventListener("change", (event) =>
  viewer.setPreset(event.target.value),
);
$("zoomIn3d").addEventListener("click", () => viewer.zoom(0.8));
$("zoomOut3d").addEventListener("click", () => viewer.zoom(1.25));
for (const name of ["orbit", "trails", "grid"])
  $(`${name}Button`).addEventListener("click", (event) => {
    const button = event.currentTarget;
    const enabled = button.getAttribute("aria-pressed") !== "true";
    button.setAttribute("aria-pressed", String(enabled));
    button.classList.toggle("active", enabled);
    if (name === "orbit" && enabled && $("viewPreset").value === "top")
      viewer.setPreset("perspective");
    viewer.setOption(name, enabled);
  });
document
  .querySelectorAll("[data-preset]")
  .forEach((button) =>
    button.addEventListener("click", () =>
      viewer.setPreset(button.dataset.preset),
    ),
  );
document
  .querySelectorAll("button[data-layout]")
  .forEach((button) =>
    button.addEventListener("click", () => setLayout(button.dataset.layout)),
  );
$("cameraGridButton").addEventListener("click", () => focusCamera(null));
$("subjectZoomButton").addEventListener("click", () =>
  setSubjectZoom(!state.subjectZoom),
);
$("resetCameras").addEventListener("click", () => setSubjectZoom(false));
$("loopButton").addEventListener("click", (event) => {
  state.loop = !state.loop;
  event.currentTarget.classList.toggle("active", state.loop);
  event.currentTarget.setAttribute("aria-pressed", String(state.loop));
});
$("frameNumber").addEventListener("change", (event) => {
  const index = clamp(
    Math.round(Number(event.target.value) || 1) - 1,
    0,
    state.frames.length - 1,
  );
  if (!state.frames[index]) return;
  setPlaying(false);
  event.target.value = index + 1;
  seek(state.frames[index].time, true);
});
let splitDrag = false;
const setSplit = (value) => {
  const split = clamp(value, 28, 72);
  $("panes").style.setProperty("--camera-share", `${split}%`);
  $("paneDivider").setAttribute("aria-valuenow", String(Math.round(split)));
};
$("paneDivider").addEventListener("pointerdown", (event) => {
  splitDrag = true;
  event.currentTarget.setPointerCapture(event.pointerId);
  document.body.classList.add("resizing-panes");
});
$("paneDivider").addEventListener("pointermove", (event) => {
  if (!splitDrag) return;
  const rect = $("panes").getBoundingClientRect();
  setSplit(((event.clientX - rect.left) / rect.width) * 100);
});
for (const event of ["pointerup", "pointercancel", "lostpointercapture"])
  $("paneDivider").addEventListener(event, () => {
    splitDrag = false;
    document.body.classList.remove("resizing-panes");
  });
$("paneDivider").addEventListener("dblclick", () => setSplit(48));
$("paneDivider").addEventListener("keydown", (event) => {
  if (!["ArrowLeft", "ArrowRight", "Home"].includes(event.key)) return;
  event.preventDefault();
  setSplit(
    event.key === "Home"
      ? 48
      : Number(event.currentTarget.getAttribute("aria-valuenow")) +
          (event.key === "ArrowLeft" ? -2 : 2),
  );
});
$("settingsButton").addEventListener("click", () =>
  $("sidebar").classList.toggle("open"),
);
$("exportButton").addEventListener(
  "click",
  () => ($("exportMenu").hidden = !$("exportMenu").hidden),
);
document.addEventListener("click", (event) => {
  if (!event.target.closest(".export-wrap")) $("exportMenu").hidden = true;
});
document.querySelectorAll("[data-export]").forEach((button) =>
  button.addEventListener("click", async () => {
    if (!state.job) return;
    $("exportMenu").hidden = true;
    notify("Preparing export");
    try {
      const response = await fetch(
        `/api/jobs/${state.job}/export/${button.dataset.export}?variant=${state.variant}`,
      );
      if (!response.ok) throw new Error((await response.json()).detail);
      const blob = await response.blob(),
        url = URL.createObjectURL(blob),
        link = document.createElement("a");
      link.href = url;
      link.download = `nrsfm_${state.variant}.${button.dataset.export}`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      notify("Export ready");
    } catch (error) {
      notify(error.message, true);
    }
  }),
);

function animate(now) {
  playback.tick(now);
  viewer.render();
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
icons();
try {
  state.config = await api("/api/config");
  $("sampleSelect").innerHTML =
    '<option value="">Samples</option>' +
    state.config.samples
      .map((s) => `<option value="${escape(s.id)}">${escape(s.title)}</option>`)
      .join("");
  $("deviceSelect").innerHTML = state.config.devices
    .map((d) => `<option value="${d}">${d === "cuda" ? "GPU (CUDA)" : "CPU"}</option>`)
    .join("");
  $("deviceSelect").value = state.config.default_device || "cpu";
  $("deviceSelect").title = state.config.gpu_name || "CPU";
  if (state.config.samples.length) {
    let remembered;
    try {
      remembered = localStorage.getItem("nrsfm.sample");
    } catch {}
    const initial =
      state.config.samples.find((sample) => sample.id === remembered) ||
      state.config.samples.find(
        (sample) => sample.id === "panoptic-pose1-6v",
      ) ||
      state.config.samples[0];
    await openSession(await post(`/api/samples/${initial.id}`, {}), true);
  } else {
    updateModels();
    $("jobStatus").textContent = "No samples installed";
  }
} catch (error) {
  $("connection").textContent = "Engine unavailable";
  notify(error.message, true);
}
