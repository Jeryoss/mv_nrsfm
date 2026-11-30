import { adjacentFrameTime } from "./view-utils.mjs";

export function clock(seconds) {
  const value = Math.max(0, seconds || 0);
  return `${String(Math.floor(value / 60)).padStart(2, "0")}:${(value % 60).toFixed(3).padStart(6, "0")}`;
}

export function createPlaybackController({ state, element, draw, icons }) {
  function setPlaying(value) {
    state.playing = value;
    state.lastTick = performance.now();
    const button = element("playButton");
    button.innerHTML = `<i data-lucide="${value ? "pause" : "play"}"></i>`;
    button.title = value
      ? "Pause synchronized views"
      : "Play synchronized views";
    button.setAttribute("aria-label", button.title);
    icons();
    state.videos.forEach((video) => {
      video.playbackRate = state.speed;
      if (value) video.play().catch(() => {});
      else video.pause();
    });
  }

  function seek(value, force = false) {
    state.time = Math.max(state.start, Math.min(value, state.duration));
    element("timeline").value = state.time;
    element("clock").textContent = clock(state.time);
    state.media.forEach((media, index) => {
      if (media?.tagName !== "VIDEO") return;
      const desired = Math.max(0, state.time + state.offsets[index]);
      if (
        force ||
        (!media.seeking && Math.abs(media.currentTime - desired) > 0.1)
      ) {
        try {
          media.currentTime = desired;
        } catch {}
      }
    });
    draw();
  }

  function updateRange() {
    if (!state.session || !state.selected.length) return false;
    const start = Math.max(
      0,
      ...state.selected.map((index) => -state.offsets[index]),
    );
    let end = Math.min(
      ...state.selected.map(
        (index) => state.session.views[index].duration - state.offsets[index],
      ),
    );
    if (element("inputSource").value === "keypoints" && state.session.archive) {
      const duration = state.session.keypoint_duration ?? state.session.duration;
      end = Math.min(
        end,
        duration - Math.max(...state.selected.map((index) => state.offsets[index])),
      );
    }
    const valid = end + 1e-6 >= start;
    state.start = start;
    state.duration = Math.max(start, end);
    element("timeline").min = start;
    element("timeline").max = state.duration || 1;
    element("timeline").disabled = !valid || end <= start;
    element("playButton").disabled = !valid || end <= start;
    element("durationLabel").textContent = clock(state.duration);
    element("timeRange").textContent = valid
      ? `${clock(start)} - ${clock(end)}`
      : "No overlapping frames";
    seek(state.time, true);
    return valid;
  }

  function step(direction) {
    setPlaying(false);
    seek(
      adjacentFrameTime(
        state.frames,
        state.time,
        direction,
        state.start,
        state.duration,
        state.sampleFps,
      ),
      true,
    );
  }

  function setSpeed(value) {
    state.speed = value;
    state.videos.forEach((video) => (video.playbackRate = value));
  }

  function tick(now) {
    if (state.playing) {
      const next = state.time + ((now - state.lastTick) / 1000) * state.speed;
      if (next >= state.duration) {
        if (state.loop && state.duration > state.start) {
          seek(
            state.start + ((next - state.start) % (state.duration - state.start)),
            true,
          );
        } else {
          seek(state.duration, true);
          setPlaying(false);
        }
      } else seek(next);
    }
    state.lastTick = now;
  }

  return { setPlaying, seek, updateRange, step, setSpeed, tick };
}
