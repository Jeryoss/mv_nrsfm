const terminal = new Set(["complete", "failed", "cancelled"]);

export function createProcessingController({
  request,
  onTask,
  onReconnect,
  onUnavailable,
  schedule = setTimeout,
  unschedule = clearTimeout,
}) {
  let active = null;
  let timer = null;

  function reset() {
    active = null;
    unschedule(timer);
    timer = null;
  }

  function retry(job, delay) {
    if (active === job) timer = schedule(() => poll(job), delay);
  }

  async function poll(job) {
    let task;
    try {
      task = await request(
        `/api/jobs/${job.id}?after=${job.cursor}&optimized_after=${job.optimizedCursor}`,
      );
    } catch (error) {
      if (active !== job) return;
      if (error.status === 400 && error.message === "job not found") {
        active = null;
        onUnavailable(job.task);
        return;
      }
      job.failures += 1;
      onReconnect(job.task);
      retry(job, Math.min(500 * 2 ** Math.min(job.failures, 4), 5000));
      return;
    }
    if (active !== job) return;
    job.task = task;
    job.failures = 0;
    job.cursor = task.cursor;
    job.optimizedCursor = task.optimized_cursor || 0;
    if (terminal.has(task.status)) active = null;
    onTask(task);
    if (active === job) retry(job, 200);
  }

  function start(task) {
    reset();
    active = { id: task.id, cursor: 0, optimizedCursor: 0, failures: 0, task };
    return poll(active);
  }

  return { start, reset };
}
