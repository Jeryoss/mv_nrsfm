export function orderedModels(models) {
  return models
    .slice()
    .sort(
      (a, b) => a.trained_views - b.trained_views || a.id.localeCompare(b.id),
    );
}

export function selectedModel(models, previous, views) {
  if (models.some((model) => model.id === previous)) return previous;
  return (
    models.find((model) => model.trained_views === views)?.id || models[0]?.id || ""
  );
}

export function initialSelection(count) {
  if (count > 1)
    return {
      mode: "multiview",
      selected: Array.from({ length: Math.min(count, 3) }, (_, i) => i),
    };
  return { mode: "single", selected: [0] };
}

export function taskPresentation(
  task,
  { reconnecting = false, stopping = false } = {},
) {
  const fitting = Boolean(task.options?.optimize);
  const active = ["starting", "queued", "running"].includes(task.status);
  const phase = active ? task.phase || task.status : task.status;
  const stage =
    phase === "fitting"
      ? 1
      : phase === "reconstructing" || task.status === "complete"
        ? 2
        : 0;
  const titles = {
    starting: "Starting",
    queued: "Queued",
    loading: "Loading model",
    preparing: fitting ? "Preparing 2D landmarks" : "Reconstructing pose",
    fitting: "Fitting 2D landmarks",
    reconstructing: "Reconstructing fitted poses",
    complete: fitting ? "Fit complete" : "Reconstruction complete",
    cancelled: fitting ? "Fit stopped" : "Reconstruction stopped",
    failed: fitting ? "Fit failed" : "Reconstruction failed",
  };
  const loss = task.optimization || {};
  return {
    active,
    fitting,
    phase,
    stage,
    title: stopping
      ? "Stopping"
      : reconnecting
        ? "Reconnecting"
        : titles[phase] || titles[task.status] || "Ready",
    detail:
      task.status === "complete"
        ? `${task.metrics?.valid_frames ?? task.frames?.length ?? 0} frames reconstructed`
        : task.status === "failed"
          ? task.message
          : task.status === "cancelled" && task.frames?.length
            ? "Original reconstruction retained"
            : task.message || "",
    epochs:
      loss.epoch != null
        ? `${loss.epoch} / ${loss.epochs}`
        : loss.status === "complete"
          ? `${loss.epochs} / ${loss.epochs}`
          : `0 / ${task.options?.fit_epochs || 100}`,
    initialLoss: Number.isFinite(loss.initial_loss) ? loss.initial_loss : null,
    finalLoss: Number.isFinite(loss.final_loss) ? loss.final_loss : null,
  };
}
