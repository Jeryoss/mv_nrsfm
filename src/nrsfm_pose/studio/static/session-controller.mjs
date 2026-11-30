export function createSessionMedia({
  container,
  colors,
  escape,
  onFrame,
  onMetadata,
  onError,
}) {
  let active = null;

  function dispose() {
    const previous = active;
    active = null;
    previous?.videos.forEach((video) => {
      video.pause();
      video.removeAttribute("src");
      video.load();
    });
  }

  function mount(meta) {
    dispose();
    container.innerHTML = meta.views
      .map(
        (view, index) =>
          `<div class="camera-tile ${index === 0 ? "selected" : ""}" data-camera="${index}" style="--camera-aspect:${view.width}/${view.height}" role="group" aria-label="${escape(view.name)}"><div class="camera-header"><label class="camera-label" title="Use ${escape(view.name)} for reconstruction"><input class="camera-use" type="checkbox" data-use-view="${index}" aria-label="Use ${escape(view.name)} for reconstruction" ${index === 0 ? "checked" : ""}><span class="view-color" style="background:${colors[index % colors.length]}"></span><span class="camera-title">${escape(view.name)}</span></label><button class="icon-button camera-focus" data-focus="${index}" aria-label="Focus ${escape(view.name)}" aria-pressed="false" title="Focus ${escape(view.name)}"><i data-lucide="maximize-2"></i></button></div><div class="camera-surface">${view.kind === "video" ? `<video muted playsinline preload="auto" src="/api/sessions/${meta.id}/media/${escape(view.file)}"></video>` : view.kind === "image" ? `<img src="/api/sessions/${meta.id}/media/${escape(view.file)}" alt="${escape(meta.title)} source image">` : '<div class="keypoint-source"></div>'}<canvas aria-label="${escape(view.name)} video and 2D overlay"></canvas></div><div class="camera-note">${view.width} x ${view.height}<span class="camera-zoom" data-zoom="${index}">1.0x</span></div></div>`,
      )
      .join("");
    const tiles = [...container.querySelectorAll(".camera-tile")];
    const media = tiles.map((tile) => tile.querySelector("video,img"));
    const surfaces = tiles.map((tile) => tile.querySelector("canvas"));
    surfaces.forEach((canvas, index) => {
      canvas.width = meta.views[index].width;
      canvas.height = meta.views[index].height;
    });
    const resources = {
      videos: media.filter((media) => media?.tagName === "VIDEO"),
      media,
      surfaces,
      rgbSurfaces: surfaces.map((canvas) => {
        const cache = container.ownerDocument.createElement("canvas");
        cache.width = canvas.width;
        cache.height = canvas.height;
        return { canvas: cache, ready: false, frame: null };
      }),
    };
    active = resources;
    media.forEach((media, index) => {
      if (!media) return;
      for (const event of ["loadeddata", "seeked", "load"])
        media.addEventListener(event, () => {
          if (active === resources) onFrame();
        });
      media.addEventListener("error", () => {
        if (active !== resources) return;
        tiles[index].querySelector(".camera-note").textContent = "Preview unavailable";
        onError(`${meta.views[index].name}: media preview unavailable`);
      });
      if (media.tagName === "VIDEO")
        media.addEventListener("loadedmetadata", () => {
          if (active === resources) onMetadata();
        });
    });
    return resources;
  }

  return { mount, dispose };
}
