// Accepts a Playwright Page or the local browser tool's Playwright adapter.
// Requires the prepared development samples; does not train or change weights.
export async function checkWorkbench(page) {
  const checks = [];
  const assert = (condition, name) => {
    if (!condition) throw new Error(name);
    checks.push({ name, status: "passed" });
  };
  const complete = async () => {
    await page
      .getByText("Complete", { exact: true })
      .waitFor({ state: "visible" });
  };
  const run = async () => {
    await page
      .getByRole("button", { name: "Reconstruct", exact: true })
      .click();
    await complete();
  };

  await page
    .getByLabel("Open a sample", { exact: true })
    .selectOption("habitat-squat");
  await complete();
  assert(
    (await page.locator(".camera-tile.selected").count()) === 3,
    "Recordings default to three selected input cameras",
  );
  assert(
    (await page.getByLabel("Align to ground truth", { exact: true }).evaluate((input) => input.checked)),
    "Reference alignment is enabled by default",
  );
  await page.getByLabel("Use View 04", { exact: true }).check();
  await run();
  assert(
    await page.getByText("60 / 60 valid frames", { exact: true }).isVisible(),
    "Four-view reconstruction uses a registered general checkpoint",
  );
  assert(
    (await page
      .locator("#poseViewport canvas")
      .getAttribute("data-valid-pose")) === "true",
    "Nonempty 3D scene",
  );
  const cameraCanvases = page.locator(".camera-tile canvas");
  const cameraStates = () =>
    cameraCanvases.evaluateAll((elements) =>
      elements.map((canvas) => ({
        media: canvas.dataset.mediaReady,
        joints: canvas.dataset.overlayJoints,
      })),
    );
  for (let index = 0; index < 4; index++) {
    await page
      .locator(`[data-camera="${index}"] canvas[data-media-ready="true"]`)
      .waitFor({ state: "visible" });
  }
  assert(
    (await cameraStates()).every(
      (canvas) => canvas.media === "true" && canvas.joints === "17",
    ),
    "RGB and 2D poses on all four views",
  );
  await page
    .getByRole("button", { name: "2D skeleton overlay", exact: true })
    .click();
  assert(
    (await cameraStates()).every(
      (canvas) => canvas.media === "true" && canvas.joints === "0",
    ),
    "Hiding poses preserves every RGB view",
  );
  await page
    .getByRole("button", { name: "2D skeleton overlay", exact: true })
    .click();
  assert(
    (await cameraStates()).every((canvas) => canvas.joints === "17"),
    "Restoring poses covers every view",
  );
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth > innerWidth,
  );
  assert(!overflow, "No horizontal overflow");

  await page.getByLabel("Playback time", { exact: true }).press("End");
  assert(
    (await page.locator("#clock").textContent()) === "00:03.933",
    "Timeline seek",
  );
  const setOffset = async (value) => {
    for (let index = 1; index <= 4; index++) {
      const offset = page.getByLabel(`View 0${index} offset in milliseconds`, {
        exact: true,
      });
      const step = Number(await offset.getAttribute("step"));
      await offset.fill(String(value - step));
      await offset.press("ArrowUp");
      await offset.press("Tab");
    }
  };
  await setOffset(-200);
  assert(
    (await page.locator("#timeRange").textContent()) ===
      "00:00.200 - 00:04.133",
    "Negative offset updates the playback range",
  );
  await run();
  assert(
    await page.getByText("60 / 60 valid frames", { exact: true }).isVisible(),
    "Negative offset retains all selected frames",
  );
  await page.getByLabel("Playback time", { exact: true }).press("End");
  assert(
    (await page.locator("#clock").textContent()) === "00:04.133" &&
      (await page
        .locator("#poseViewport canvas")
        .getAttribute("data-valid-pose")) === "true",
    "Shifted final frame is reachable with its 3D pose",
  );
  await page.getByRole("button", { name: "Go to start", exact: true }).click();
  assert(
    (await page.locator("#clock").textContent()) === "00:00.200",
    "Start returns to the shifted first frame",
  );
  await setOffset(0);
  await run();
  await page.getByLabel("Model checkpoint", { exact: true }).selectOption("multiview-5");
  await page.getByLabel("Use View 04", { exact: true }).uncheck();
  assert(
    (await page
      .locator("#modelSelect")
      .evaluate((element) => element.value)) === "multiview-5",
    "Removing an input camera preserves the selected checkpoint",
  );
  await run();
  assert(
    await page.getByText("60 / 60 valid frames", { exact: true }).isVisible(),
    "Three-view reconstruction",
  );
  assert(
    (await cameraStates()).every((canvas) => canvas.joints === "17"),
    "Unselected fourth view retains its 2D pose",
  );
  await page.getByLabel("Use View 04", { exact: true }).check();
  assert(
    (await page
      .locator("#modelSelect")
      .evaluate((element) => element.value)) === "multiview-5",
    "Adding an input camera preserves the selected checkpoint",
  );
  await run();
  assert(
    await page.getByText("60 / 60 valid frames", { exact: true }).isVisible(),
    "Four-view reconstruction",
  );

  await page
    .getByLabel("Open a sample", { exact: true })
    .selectOption("human36m-frame-1");
  await complete();
  assert(
    (await page.locator("#runSelected").isEnabled()) &&
      (await page.locator("#fitButton").isEnabled()) &&
      (await page.locator("#modelSelect").evaluate((element) => element.value)) === "multiview-5",
    "The selected multi-view-trained model also reconstructs a single-camera frame",
  );
  assert(
    !(await page
      .getByRole("button", { name: "Play synchronized views", exact: true })
      .isEnabled()),
    "Independent frame cannot masquerade as video",
  );
  assert(
    (await page.locator("#singleMode,#multiMode,#quickSingle,#quickMulti").count()) === 0,
    "Camera count replaces the separate reconstruction-mode controls",
  );
  await page.getByLabel("2D observations", { exact: true }).selectOption("rgb");
  assert(
    (await page.locator("#inputSource").evaluate((el) => el.value)) === "rgb",
    "RGB observations remain selectable without substituting a checkpoint",
  );
  assert(
    (await page
      .locator('#modelSelect option[value="single-habitat"]')
      .count()) === 0,
    "Habitat-tuned model is absent from the workbench",
  );
  assert(
    !(await page.getByLabel("Ground truth", { exact: true }).isEnabled()),
    "Changing observations clears the previous comparison until reconstruction",
  );
  return checks;
}

export async function checkLayout(page) {
  const layout = await page.evaluate(() => {
    const bounds = (element) => {
      const rect = element.getBoundingClientRect();
      return {
        x: rect.x + scrollX,
        y: rect.y + scrollY,
        width: rect.width,
        height: rect.height,
      };
    };
    const within = (inner, outer) =>
      inner.x >= outer.x &&
      inner.y >= outer.y &&
      inner.x + inner.width <= outer.x + outer.width &&
      inner.y + inner.height <= outer.y + outer.height;
    const heading = bounds(document.querySelector("h1"));
    const actions = bounds(document.querySelector(".appbar-actions"));
    const transport = bounds(document.querySelector(".transport"));
    const controls = [...document.querySelector(".transport").children]
      .map(bounds)
      .filter((rect) => rect.width && rect.height);
    const intersects = (first, second) =>
      first.x < second.x + second.width - 1 &&
      first.x + first.width > second.x + 1 &&
      first.y < second.y + second.height - 1 &&
      first.y + first.height > second.y + 1;
    const panel = document.querySelector("#taskPanel");
    const taskBounds = bounds(panel);
    const taskControls = [
      ...panel.querySelectorAll(
        ".task-heading > *, .task-stages > *, .task-details > *, progress",
      ),
    ]
      .map(bounds)
      .filter((rect) => rect.width && rect.height);
    const fitBounds = bounds(document.querySelector(".offline-fit"));
    const fitControls = [...document.querySelector(".offline-fit").children]
      .map(bounds)
      .filter((rect) => rect.width && rect.height);
    return {
      viewport: { width: innerWidth, height: innerHeight },
      horizontalOverflow: document.documentElement.scrollWidth > innerWidth,
      headerOverlap: heading.x + heading.width > actions.x,
      taskOverflow: taskControls.some((rect) => !within(rect, taskBounds)),
      fitControlsOverflow: fitControls.some((rect) => !within(rect, fitBounds)),
      fitControlsOverlap: fitControls.some((rect, index) =>
        fitControls.slice(index + 1).some((other) => intersects(rect, other)),
      ),
      transportOverflow: controls.some((rect) => !within(rect, transport)),
      transportOverlap: controls.some((rect, index) =>
        controls.slice(index + 1).some((other) => intersects(rect, other)),
      ),
      pose: bounds(document.querySelector("#poseViewport")),
      cameras: [...document.querySelectorAll(".camera-tile")].map((tile) => {
        const rect = bounds(tile);
        const label = bounds(tile.querySelector(".camera-label"));
        const note = bounds(tile.querySelector(".camera-note"));
        const canvas = tile.querySelector("canvas");
        return {
          tile: rect,
          labelInside: within(label, rect),
          noteInside: within(note, rect),
          captionsOverlap: label.y + label.height > note.y,
          media: canvas.dataset.mediaReady,
          joints: canvas.dataset.overlayJoints,
        };
      }),
    };
  });
  if (
    layout.horizontalOverflow ||
    layout.headerOverlap ||
    layout.taskOverflow ||
    layout.fitControlsOverflow ||
    layout.fitControlsOverlap ||
    layout.transportOverflow ||
    layout.transportOverlap ||
    layout.pose.height < 240 ||
    layout.cameras.some(
      (camera) =>
        !camera.labelInside || !camera.noteInside || camera.captionsOverlap,
    )
  ) {
    throw new Error(`Layout bounds failed: ${JSON.stringify(layout)}`);
  }
  return layout;
}
