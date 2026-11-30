import test from "node:test";
import assert from "node:assert/strict";
import { clock, createPlaybackController } from "../../src/nrsfm_pose/studio/static/playback-controller.mjs";
import { createProcessingController } from "../../src/nrsfm_pose/studio/static/processing-controller.mjs";
import { createSessionMedia } from "../../src/nrsfm_pose/studio/static/session-controller.mjs";

function video() {
  const listeners = new Map();
  return {
    tagName: "VIDEO", currentTime: 0, seeking: false, paused: 0, unloaded: 0,
    play: () => Promise.resolve(),
    pause() { this.paused += 1; },
    load() { this.unloaded += 1; },
    removeAttribute() {},
    addEventListener(event, callback) { listeners.set(event, callback); },
    emit(event) { listeners.get(event)?.(); },
  };
}

function playbackFixture() {
  const elements = new Map();
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, { setAttribute() {} });
    return elements.get(id);
  };
  element("inputSource").value = "keypoints";
  const media = [video(), video()];
  const state = {
    session: { views: [{ duration: 2 }, { duration: 2 }], duration: 2, archive: "poses.npz" },
    selected: [0, 1], offsets: [0, 0], media, videos: media,
    time: 0, start: 0, duration: 2, speed: 1, playing: false, loop: false,
    frames: [{ time: 0 }, { time: 0.5 }, { time: 1 }], sampleFps: 2,
  };
  let draws = 0;
  const controller = createPlaybackController({ state, element, draw: () => draws++, icons() {} });
  return { controller, state, element, draws: () => draws };
}

test("playback retains shifted time ranges and synchronizes each media offset", () => {
  const { controller, state, element } = playbackFixture();
  state.offsets = [-0.2, -0.2];
  assert.equal(controller.updateRange(), true);
  assert.equal(state.start, 0.2);
  assert.equal(state.duration, 2.2);
  controller.seek(1, true);
  assert.equal(state.media[0].currentTime, 0.8);
  assert.equal(state.media[1].currentTime, 0.8);
  assert.equal(element("clock").textContent, "00:01.000");
});

test("nonoverlapping recordings disable playback", () => {
  const { controller, state, element } = playbackFixture();
  state.offsets = [0, 3];
  assert.equal(controller.updateRange(), false);
  assert.equal(element("playButton").disabled, true);
  assert.equal(element("timeRange").textContent, "No overlapping frames");
});

test("stepping pauses and follows reconstructed timestamps", () => {
  const { controller, state } = playbackFixture();
  state.time = 0.1;
  controller.step(1);
  assert.equal(state.time, 0.5);
  controller.step(-1);
  assert.equal(state.time, 0);
  assert.equal(state.playing, false);
  assert.ok(state.videos.every((video) => video.paused === 2));
});

test("playback speed, looping and end-of-recording remain independent of reconstruction", () => {
  const { controller, state } = playbackFixture();
  controller.setSpeed(2);
  assert.ok(state.videos.every((video) => video.playbackRate === 2));
  controller.setPlaying(true);
  state.lastTick = 0;
  state.loop = true;
  controller.tick(1250);
  assert.equal(state.time, 0.5);
  assert.equal(state.playing, true);
  state.loop = false;
  controller.tick(2500);
  assert.equal(state.time, 2);
  assert.equal(state.playing, false);
});

test("clock formatting is stable for missing and negative times", () => {
  assert.equal(clock(undefined), "00:00.000");
  assert.equal(clock(-1), "00:00.000");
  assert.equal(clock(61.25), "01:01.250");
});

function processingFixture(request) {
  const scheduled = new Map();
  const updates = [], reconnects = [], missing = [], urls = [];
  let key = 0;
  const controller = createProcessingController({
    request: async (url) => { urls.push(url); return request(url); },
    onTask: (task) => updates.push(task),
    onReconnect: (task) => reconnects.push(task),
    onUnavailable: (task) => missing.push(task),
    schedule: (callback, delay) => { scheduled.set(++key, { callback, delay }); return key; },
    unschedule: (key) => scheduled.delete(key),
  });
  async function advance() {
    const [key, { callback }] = scheduled.entries().next().value;
    scheduled.delete(key);
    await callback();
  }
  return { controller, updates, reconnects, missing, urls, scheduled, advance };
}

test("processing advances both cursors and stops polling terminal jobs", async () => {
  const responses = [
    { id: "one", status: "running", cursor: 2, optimized_cursor: 1 },
    { id: "one", status: "complete", cursor: 3, optimized_cursor: 3 },
  ];
  const fixture = processingFixture(() => responses.shift());
  await fixture.controller.start({ id: "one" });
  await fixture.advance();
  assert.deepEqual(fixture.urls, [
    "/api/jobs/one?after=0&optimized_after=0",
    "/api/jobs/one?after=2&optimized_after=1",
  ]);
  assert.equal(fixture.updates.length, 2);
  assert.equal(fixture.scheduled.size, 0);
});

test("processing reconnects without dropping its last task or cursors", async () => {
  let attempts = 0;
  const fixture = processingFixture(() => {
    if (++attempts === 1) throw new Error("Connection lost");
    return { id: "one", status: "complete", cursor: 1 };
  });
  const initial = { id: "one", status: "running" };
  await fixture.controller.start(initial);
  assert.deepEqual(fixture.reconnects, [initial]);
  assert.equal([...fixture.scheduled.values()][0].delay, 1000);
  await fixture.advance();
  assert.equal(fixture.updates[0].status, "complete");
});

test("a missing job is terminal rather than retried forever", async () => {
  const fixture = processingFixture(() => {
    throw Object.assign(new Error("job not found"), { status: 400 });
  });
  await fixture.controller.start({ id: "one" });
  assert.equal(fixture.missing.length, 1);
  assert.equal(fixture.scheduled.size, 0);
});

test("reset ignores an in-flight response from the previous session", async () => {
  let finish;
  const fixture = processingFixture(() => new Promise((resolve) => { finish = resolve; }));
  const pending = fixture.controller.start({ id: "old" });
  fixture.controller.reset();
  finish({ id: "old", status: "complete", cursor: 1 });
  await pending;
  assert.equal(fixture.updates.length, 0);
  assert.equal(fixture.scheduled.size, 0);
});

test("reset clears a scheduled processing poll", async () => {
  const fixture = processingFixture(() => ({ id: "one", status: "running", cursor: 0 }));
  await fixture.controller.start({ id: "one" });
  assert.equal(fixture.scheduled.size, 1);
  fixture.controller.reset();
  assert.equal(fixture.scheduled.size, 0);
});

function sessionFixture() {
  const sources = [video(), video()];
  let mounted = -1;
  const canvases = [{}, {}], notes = [{}, {}];
  const container = {
    set innerHTML(value) { this.markup = value; mounted++; },
    ownerDocument: { createElement: () => ({}) },
    querySelectorAll: () => [{
      querySelector: (selector) => selector === "video,img" ? sources[mounted]
        : selector === "canvas" ? canvases[mounted] : notes[mounted],
    }],
  };
  let draws = 0, metadata = 0;
  const errors = [];
  const controller = createSessionMedia({
    container, colors: ["#fff"], escape: (text) => text,
    onFrame: () => draws++, onMetadata: () => metadata++, onError: (error) => errors.push(error),
  });
  const meta = { id: "one", title: "Clip", views: [{ kind: "video", file: "view.mp4", name: "View", width: 640, height: 480 }] };
  return { controller, meta, sources, container, errors, counts: () => ({ draws, metadata }) };
}

test("session media allocates matching overlay and RGB cache dimensions", () => {
  const { controller, meta, sources, counts } = sessionFixture();
  const resources = controller.mount(meta);
  assert.deepEqual(resources.videos, [sources[0]]);
  assert.equal(resources.surfaces[0].width, 640);
  assert.equal(resources.rgbSurfaces[0].canvas.height, 480);
  sources[0].emit("loadeddata");
  sources[0].emit("loadedmetadata");
  assert.deepEqual(counts(), { draws: 1, metadata: 1 });
});

test("switching sessions releases recordings and ignores their late events", () => {
  const { controller, meta, sources, counts, errors } = sessionFixture();
  controller.mount(meta);
  controller.mount({ ...meta, id: "two" });
  assert.equal(sources[0].paused, 1);
  assert.equal(sources[0].unloaded, 1);
  sources[0].emit("loadeddata");
  sources[0].emit("error");
  sources[1].emit("loadeddata");
  assert.deepEqual(counts(), { draws: 1, metadata: 0 });
  assert.deepEqual(errors, []);
});

test("active media errors remain visible while disposed media cannot redraw", () => {
  const { controller, meta, sources, counts, errors } = sessionFixture();
  controller.mount(meta);
  sources[0].emit("error");
  assert.deepEqual(errors, ["View: media preview unavailable"]);
  controller.dispose();
  sources[0].emit("loadeddata");
  assert.equal(counts().draws, 0);
});
