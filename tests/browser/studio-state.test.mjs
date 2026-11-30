import test from "node:test";
import assert from "node:assert/strict";
import {
  orderedModels,
  selectedModel,
  initialSelection,
  taskPresentation,
} from "../../src/nrsfm_pose/studio/static/studio-state.mjs";

const models = [3, 4, 5].map((views) => ({
  id: `multi-${views}`,
  mode: "multiview",
  trained_views: views,
}));
test("real multi-camera recordings start in multi-view mode", () => {
  assert.deepEqual(initialSelection(6), {
    mode: "multiview",
    selected: [0, 1, 2],
  });
  assert.deepEqual(orderedModels([...models].reverse()), models);
});
test("training view count does not restrict input view count", () => {
  for (const views of [1, 2, 3, 4, 5, 6]) {
    assert.equal(selectedModel(models, "multi-5", views), "multi-5");
  }
  assert.deepEqual(initialSelection(1), {
    mode: "single",
    selected: [0],
  });
});
test("the initial model defaults to a matching count without restricting choices", () => {
  assert.equal(selectedModel(models, "", 4), "multi-4");
  assert.equal(selectedModel(models, "", 1), "multi-3");
  assert.equal(selectedModel([], "removed-model", 1), "");
  assert.deepEqual(models.map((model) => model.trained_views), [3, 4, 5]);
});
test("larger recordings still default to three input cameras", () => {
  assert.deepEqual(initialSelection(8).selected, [0, 1, 2]);
  assert.deepEqual(initialSelection(2).selected, [0, 1]);
});
test("fitting has a distinct immediate starting state", () => {
  const view = taskPresentation({
    status: "starting",
    options: { optimize: true, fit_epochs: 50 },
  });
  assert.equal(view.title, "Starting");
  assert.equal(view.active, true);
  assert.equal(view.epochs, "0 / 50");
});
test("fitting exposes its stage, epochs and real loss", () => {
  const view = taskPresentation({
    status: "running",
    phase: "fitting",
    options: { optimize: true },
    optimization: { epoch: 4, epochs: 50, initial_loss: 0.2, final_loss: 0.1 },
  });
  assert.equal(view.title, "Fitting 2D landmarks");
  assert.equal(view.stage, 1);
  assert.equal(view.epochs, "4 / 50");
  assert.equal(view.finalLoss, 0.1);
});
test("reconstruction after fitting is not presented as completed yet", () => {
  const view = taskPresentation({
    status: "running",
    phase: "reconstructing",
    options: { optimize: true },
  });
  assert.equal(view.stage, 2);
  assert.equal(view.active, true);
  assert.equal(view.title, "Reconstructing fitted poses");
});
test("completion remains explicit even with a stale phase", () => {
  const view = taskPresentation({
    status: "complete",
    phase: "fitting",
    options: { optimize: true },
    optimization: { status: "complete", epochs: 50 },
  });
  assert.equal(view.title, "Fit complete");
  assert.equal(view.active, false);
  assert.equal(view.epochs, "50 / 50");
});
test("reconnection does not pretend that the server stopped", () => {
  const view = taskPresentation(
    { status: "running", phase: "fitting", options: { optimize: true } },
    { reconnecting: true },
  );
  assert.equal(view.active, true);
  assert.equal(view.title, "Reconnecting");
});
test("stop and failure are distinguished from successful completion", () => {
  assert.equal(
    taskPresentation({ status: "running" }, { stopping: true }).title,
    "Stopping",
  );
  assert.equal(
    taskPresentation({
      status: "cancelled",
      options: { optimize: true },
      frames: [{}],
    }).detail,
    "Original reconstruction retained",
  );
  assert.equal(
    taskPresentation({
      status: "failed",
      message: "Bad observations",
      options: { optimize: true },
    }).title,
    "Fit failed",
  );
});
