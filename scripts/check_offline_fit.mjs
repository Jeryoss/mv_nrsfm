// Requires the optional local six-camera Panoptic sample and desktop layout.
export async function checkOfflineFit(page) {
  const checks = [];
  const assert = (condition, name) => {
    if (!condition) throw new Error(name);
    checks.push({ name, status: "passed" });
  };
  const complete = async () => {
    // The local browser adapter bounds each wait more tightly than Playwright.
    for (let attempt = 0; attempt < 6; attempt++) {
      try {
        await page
          .getByText("Complete", { exact: true })
          .waitFor({ state: "visible" });
        return;
      } catch (error) {
        const status = await page.locator("#jobStatus").textContent();
        if (status === "Complete") return;
        if (attempt === 5 || /Failed|Cancelled/i.test(status)) throw error;
      }
    }
  };
  const pose = page.locator("#poseViewport canvas");
  const epochs = page.getByLabel("Fitting epochs", { exact: true });
  const setEpochs = async (value) => {
    await epochs.fill(String(value - 1));
    await epochs.press("ArrowUp");
    await epochs.press("Tab");
  };
  const run = () =>
    page.getByRole("button", { name: "Fit 2D landmarks", exact: true }).click();

  await page
    .getByLabel("Open a sample", { exact: true })
    .selectOption("panoptic-pose1-6v");
  await complete();
  for (const name of ["HD 00_01", "HD 00_07", "HD 00_17"])
    await page.getByLabel(`Use ${name} for reconstruction`, { exact: true }).check();
  await page.getByLabel("Model checkpoint", { exact: true }).selectOption("multiview-5");
  assert(
    (await page.locator(".camera-tile.selected").count()) === 6,
    "Six synchronized cameras can be selected",
  );
  assert(
    (await page.locator("#runSelected").isEnabled()),
    "Six-view inference is available without mandatory fitting",
  );
  assert(
    (await page.locator("#modelSelect").evaluate((el) => el.value)) ===
      "multiview-5",
    "Six-view fit uses the explicitly selected five-view-trained model",
  );
  assert(
    (await page.locator("#selectionSummary").textContent()) ===
      "6 / 6 selected",
    "Input camera selection is independent of checkpoint training count",
  );
  await setEpochs(5);
  await run();
  assert(
    (await page.locator("#taskPanel").getAttribute("data-active")) === "true" &&
      (await page.locator("#taskProgress").isVisible()),
    "Fitting visibly starts from its own explicit action",
  );
  assert(
    !(await epochs.isEnabled()) &&
      !(await page.locator("#fitButton").isEnabled()),
    "Fitting configuration is locked while running",
  );
  assert(
    (
      await page
        .locator("[data-use-view]")
        .evaluateAll((elements) => elements.map((el) => el.disabled))
    ).every(Boolean),
    "Camera inputs are locked while fitting",
  );
  await complete();
  assert(
    (await pose.getAttribute("data-result-variant")) === "optimized",
    "Successful fit displays its own reconstruction",
  );
  const initial = Number(
    await page.locator("#fitLoss").getAttribute("data-initial-loss"),
  );
  const final = Number(
    await page.locator("#fitLoss").getAttribute("data-final-loss"),
  );
  assert(
    Number.isFinite(initial) && initial > 0 && final <= initial,
    "Displayed 2D objective does not regress from initialization",
  );
  for (let index = 0; index < 6; index++)
    await page
      .locator(`[data-camera="${index}"] canvas[data-media-ready="true"]`)
      .waitFor({ state: "visible" });
  assert(
    (
      await page
        .locator(".camera-tile canvas")
        .evaluateAll((elements) =>
          elements.map((el) => el.dataset.overlayJoints === "17"),
        )
    ).every(Boolean),
    "All six real-camera previews retain their pose overlays",
  );
  const fittedError = await page.locator("#errorMetric").textContent();
  await page.locator("#originalResult").click();
  assert(
    (await pose.getAttribute("data-result-variant")) === "original" &&
      (await page.locator("#processingLabel").textContent()) === "Processing",
    "Original predictions and metrics remain independently available",
  );
  await page.locator("#fittedResult").click();
  assert(
    (await pose.getAttribute("data-result-variant")) === "optimized" &&
      (await page.locator("#processingLabel").textContent()) ===
        "Offline fit" &&
      (await page.locator("#errorMetric").textContent()) === fittedError,
    "Returning to the fit restores its metrics and offline timing",
  );
  await page.getByLabel("Ground truth", { exact: true }).check();
  await page.getByLabel("Align to ground truth", { exact: true }).check();
  await page.getByRole("button", { name: "Next frame", exact: true }).click();
  assert(
    (await pose.getAttribute("data-valid-pose")) === "true" &&
      (await page.locator("#errorMetric").textContent()) === fittedError,
    "Fitted playback and ground-truth display do not alter pose metrics",
  );

  await setEpochs(100);
  assert(
    (await pose.getAttribute("data-result-variant")) === "optimized" &&
      (await page.locator("#frameStatus").textContent()) ===
        "34 / 34 valid frames",
    "Editing the next fit's epochs preserves the current result",
  );
  await run();
  await page
    .locator('#taskPanel[data-phase="fitting"]')
    .waitFor({ state: "visible" });
  await page
    .getByRole("button", { name: "Stop processing", exact: true })
    .click();
  await page
    .locator("#jobStatus")
    .getByText("Cancelled", { exact: true })
    .waitFor({ state: "visible" });
  assert(
    !(await page.locator("#fittedResult").isEnabled()) &&
      (await page.locator("#frameStatus").textContent()) ===
        "34 / 34 valid frames" &&
      (await pose.getAttribute("data-result-variant")) === "original",
    "Cancelled fitting preserves the complete original result",
  );
  assert(
    await page
      .getByRole("button", { name: "Export reconstruction", exact: true })
      .isEnabled(),
    "Original results remain exportable after cancelling a fit",
  );
  await setEpochs(5);
  await run();
  await complete();
  assert(
    (await pose.getAttribute("data-result-variant")) === "optimized",
    "Fitting can restart after cancellation",
  );
  return checks;
}
