// Run on a desktop viewport with the prepared six-camera Panoptic demo.
export async function checkViewer(page) {
  const checks = [];
  const assert = (condition, name) => {
    if (!condition) throw new Error(name);
    checks.push({ name, status: "passed" });
  };
  const complete = () =>
    page.getByText("Complete", { exact: true }).waitFor({ state: "visible" });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const pose = page.locator("#poseViewport canvas");
  const surfaces = page.locator(".camera-tile canvas");
  await page
    .getByLabel("Open a sample", { exact: true })
    .selectOption("panoptic-pose1-6v");
  await complete();
  await button("Reconstruct").click();
  await complete();
  for (let index = 0; index < 6; index++)
    await page
      .locator(`[data-camera="${index}"] canvas[data-media-ready="true"]`)
      .waitFor({ state: "visible" });
  const originalMetric = await page.locator("#errorMetric").textContent();
  assert(
    await page.getByText("34 / 34 valid frames", { exact: true }).isVisible(),
    "Real three-view reconstruction remains available",
  );
  assert(
    (
      await surfaces.evaluateAll((elements) =>
        elements.map((canvas) => {
          const rect = canvas.getBoundingClientRect();
          return (
            Math.abs(rect.width / rect.height - canvas.width / canvas.height) <
            0.01
          );
        }),
      )
    ).every(Boolean),
    "Camera surfaces preserve source aspect ratios",
  );
  await button("Frame subjects").click();
  assert(
    (
      await surfaces.evaluateAll((elements) =>
        elements.map((canvas) => Number(canvas.dataset.zoom)),
      )
    ).every((scale) => scale > 1),
    "All camera subjects can be framed together",
  );
  await button("Fit recordings").click();
  assert(
    (
      await surfaces.evaluateAll((elements) =>
        elements.map((canvas) => Number(canvas.dataset.zoom)),
      )
    ).every((scale) => scale === 1),
    "Source framing is fully recoverable",
  );
  await button("Focus HD 00_10").click();
  assert(
    (await page
      .locator(".camera-tile.featured")
      .getAttribute("data-camera")) === "1",
    "Individual camera focus",
  );
  assert(
    await page.getByText("3 selected", { exact: true }).isVisible(),
    "Camera focus does not change inference views",
  );
  await button("Camera grid").click();
  assert(
    (await page.locator(".camera-tile.featured").count()) === 0,
    "Return from camera focus to grid",
  );
  await button("Cameras only").click();
  assert(
    !(await page.locator(".pose-pane").isVisible()),
    "Camera-only viewing layout",
  );
  await button("3D only").click();
  assert(
    !(await page.locator(".camera-pane").isVisible()),
    "3D-only viewing layout",
  );
  await page.getByLabel("3D viewpoint", { exact: true }).selectOption("front");
  const front = await pose.getAttribute("data-camera-position");
  await page.getByLabel("3D viewpoint", { exact: true }).selectOption("side");
  assert(
    front !== (await pose.getAttribute("data-camera-position")),
    "Front and side viewpoints change scene orientation",
  );
  await page.getByLabel("3D viewpoint", { exact: true }).selectOption("top");
  await button("Look along Z").click();
  assert(
    (await page.locator("#viewPreset").evaluate((element) => element.value)) ===
      "front",
    "Interactive orientation axes select a matching preset",
  );
  await button("Orbit 3D view").click();
  const beforeOrbit = await pose.getAttribute("data-camera-position");
  await button("Motion trails").click();
  assert(
    (await pose.getAttribute("data-trails")) === "true",
    "Motion trails can be enabled",
  );
  await button("Floor grid").click();
  assert(
    (await pose.getAttribute("data-grid")) === "false",
    "Floor grid visibility control",
  );
  assert(
    beforeOrbit !== (await pose.getAttribute("data-camera-position")),
    "Automatic orbit moves the real Three.js camera",
  );
  await button("Orbit 3D view").click();
  const beforeZoom = await pose.getAttribute("data-camera-position");
  await button("Zoom in 3D").click();
  assert(
    beforeZoom !== (await pose.getAttribute("data-camera-position")),
    "3D zoom control",
  );
  await button("Reset 3D view").click();
  await button("Compare cameras and 3D").click();
  const divider = page.getByRole("separator", {
    name: "Camera and 3D split",
    exact: true,
  });
  await divider.press("Home");
  await divider.press("ArrowRight");
  assert(
    (await divider.getAttribute("aria-valuenow")) === "50",
    "Keyboard-adjustable camera and 3D split",
  );
  await divider.press("Home");
  const frame = page.getByLabel("Frame number", { exact: true });
  await frame.fill("2");
  await frame.press("ArrowUp");
  await frame.press("Tab");
  assert(
    (await page.locator("#viewportFrame").textContent()).trim() === "03 / 34",
    "Jump directly to a processed frame",
  );
  await button("Previous frame").click();
  assert(
    (await page.locator("#viewportFrame").textContent()).trim() === "02 / 34",
    "Previous frame follows processed timestamps",
  );
  await button("Next frame").click();
  assert(
    (await page.locator("#viewportFrame").textContent()).trim() === "03 / 34",
    "Next frame follows processed timestamps",
  );
  await button("Loop playback").click();
  assert(
    (await button("Loop playback").getAttribute("aria-pressed")) === "true",
    "Loop playback control",
  );
  await button("Loop playback").click();
  await button("Floor grid").click();
  await button("Motion trails").click();
  await page
    .getByLabel("3D viewpoint", { exact: true })
    .selectOption("perspective");
  await button("Frame subjects").click();
  assert(
    originalMetric === (await page.locator("#errorMetric").textContent()),
    "Inspection controls leave reconstruction metrics unchanged",
  );
  return checks;
}

export async function checkReferenceControls(page) {
  const checks = [];
  const assert = (condition, name) => {
    if (!condition) throw new Error(name);
    checks.push({ name, status: "passed" });
  };
  const button = (name) => page.getByRole("button", { name, exact: true });
  const complete = () =>
    page.getByText("Complete", { exact: true }).waitFor({ state: "visible" });
  const pose = page.locator("#poseViewport canvas");
  await page
    .getByLabel("Open a sample", { exact: true })
    .selectOption("panoptic-pose1-6v");
  await complete();
  assert(
    (await page
      .locator("#sampleSelect")
      .evaluate((element) => element.value)) === "panoptic-pose1-6v",
    "Selected example remains visible in the sample selector",
  );
  await button("Reconstruct selected views").click();
  await complete();
  assert(
    (await page
      .locator("[data-use-view]")
      .evaluateAll(
        (elements) => elements.filter((input) => input.checked).length,
      )) === 3,
    "Inline controls select three reconstruction cameras by default",
  );
  const metric = await page.locator("#errorMetric").textContent();
  assert(
    (await page.getByLabel("Align to ground truth", { exact: true }).evaluate((input) => input.checked)) &&
      (await pose.getAttribute("data-coordinate-space")) === "ground-truth",
    "Available ground truth is aligned by default",
  );
  await page.getByLabel("Align to ground truth", { exact: true }).uncheck();
  await page.getByLabel("Ground truth", { exact: true }).check();
  assert(
    (await pose.getAttribute("data-reference-visible")) === "true",
    "Ground truth can be shown in relative space",
  );
  await page.getByLabel("Align to ground truth", { exact: true }).check();
  assert(
    (await pose.getAttribute("data-coordinate-space")) === "ground-truth",
    "Prediction can be displayed in ground-truth coordinates",
  );
  assert(
    (await pose.getAttribute("data-floor-y")) === "0",
    "Aligned comparison uses a stable reference-ankle floor",
  );
  assert(
    (await page.locator("#coordinateLabel").textContent()) === "GT ALIGNED / m",
    "Metric reference space is distinguished from normalized pose",
  );
  await page.getByLabel("Ground truth", { exact: true }).uncheck();
  assert(
    (await pose.getAttribute("data-reference-visible")) === "false" &&
      (await pose.getAttribute("data-valid-pose")) === "true",
    "Hiding ground truth keeps the prediction visible",
  );
  assert(
    (await pose.getAttribute("data-coordinate-space")) === "ground-truth",
    "Ground-truth visibility does not undo comparison alignment",
  );
  await page.getByLabel("Ground truth", { exact: true }).check();
  await page.getByLabel("Align to ground truth", { exact: true }).uncheck();
  assert(
    (await pose.getAttribute("data-coordinate-space")) === "relative",
    "Original relative display is recoverable",
  );
  assert(
    metric === (await page.locator("#errorMetric").textContent()),
    "Comparison controls leave measured reconstruction error unchanged",
  );
  await page.getByLabel("Use HD 00_13 for reconstruction", { exact: true }).uncheck();
  await page.getByLabel("Use HD 00_28 for reconstruction", { exact: true }).uncheck();
  await page
    .getByLabel("Use HD 00_10 for reconstruction", { exact: true })
    .check();
  assert(
    (
      await page
        .locator("[data-use-view]")
        .evaluateAll((elements) => elements.map((input) => input.checked))
    ).join(",") === "false,true,false,false,false,false",
    "Single-camera choice is available on the camera tile",
  );
  assert(
    await page
      .getByLabel("Use HD 00_10", { exact: true })
      .evaluate((input) => input.checked),
    "Tile selection stays synchronized with session settings",
  );
  assert(
    (await button("Reconstruct selected views").isEnabled()) &&
      (await page.locator("#fitButton").isEnabled()),
    "Single-camera input can use the selected general checkpoint",
  );
  await page.getByLabel("Use HD 00_13 for reconstruction", { exact: true }).check();
  await page
    .getByLabel("Use HD 00_28 for reconstruction", { exact: true })
    .uncheck();
  assert(
    (await button("Reconstruct selected views").isEnabled()) &&
      (await page.locator("#selectionSummary").textContent()) ===
        "2 / 6 selected" &&
      (await page.locator("#fitButton").isEnabled()),
    "Two-camera input permits inference and optional fitting independently",
  );
  await page
    .getByLabel("Use HD 00_28 for reconstruction", { exact: true })
    .check();
  await button("Reconstruct selected views").click();
  await complete();
  await page.getByLabel("Align to ground truth", { exact: true }).check();
  return checks;
}
