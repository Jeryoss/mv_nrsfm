import { test } from "@playwright/test";
import { checkWorkbench, checkLayout } from "../../scripts/check_workbench.mjs";
import {
  checkViewer,
  checkReferenceControls,
} from "../../scripts/check_viewer.mjs";
import { checkOfflineFit } from "../../scripts/check_offline_fit.mjs";

test("six-view offline 2D fitting", async ({ page }) => {
  test.setTimeout(180_000);
  await page.goto(process.env.NRSFM_URL || "http://127.0.0.1:8770");
  await page
    .locator("#sessionTitle")
    .filter({ hasNotText: "No recordings" })
    .waitFor({ state: "visible" });
  test.skip(
    !(await page
      .locator('#sampleSelect option[value="panoptic-pose1-6v"]')
      .count()),
    "Local six-view Panoptic sample is not installed",
  );
  await checkOfflineFit(page);
});

test("real-camera viewer controls", async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto(process.env.NRSFM_URL || "http://127.0.0.1:8770");
  await page
    .locator("#sessionTitle")
    .filter({ hasNotText: "No recordings" })
    .waitFor({ state: "visible" });
  test.skip(
    !(await page
      .locator('#sampleSelect option[value="panoptic-pose1-6v"]')
      .count()),
    "Six-camera Panoptic demo is not installed",
  );
  await checkViewer(page);
  await checkReferenceControls(page);
});

test("prepared local workbench", async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto(process.env.NRSFM_URL || "http://127.0.0.1:8770");
  await page.locator('#sampleSelect option[value="panoptic-pose1-6v"]').waitFor({ state: "attached" });
  test.skip(
    !(await page.locator('#sampleSelect option[value="habitat-squat"]').count()),
    "Optional legacy Habitat sample is not installed",
  );
  await checkWorkbench(page);
});

test("responsive camera captions and borders", async ({ page }) => {
  await page.goto(process.env.NRSFM_URL || "http://127.0.0.1:8770");
  await page
    .locator("#sessionTitle")
    .filter({ hasNotText: "No recordings" })
    .waitFor({ state: "visible" });
  await page
    .getByLabel("Open a sample", { exact: true })
    .selectOption("panoptic-pose1-6v");
  await page
    .getByText("Complete", { exact: true })
    .waitFor({ state: "visible" });
  for (const [width, height] of [
    [320, 740],
    [390, 844],
    [768, 900],
    [1024, 768],
    [1101, 480],
    [1440, 900],
    [1920, 1080],
  ]) {
    await page.setViewportSize({ width, height });
    await checkLayout(page);
  }
});
