/**
 * Prefetch model weights with a bounded lookahead, then initialize sessions
 * in stable model order. No more than `concurrency` download promises are
 * outstanding at once, limiting peak memory as well as network concurrency.
 *
 * fetchModel(model, signal) -> { bytes, fromCache, cacheSaved }
 * initialize(model, data) -> ONNX inference session
 * onReady(model, session) -> register session in the worker
 *
 * No library dependencies: useful for unit-testing without ONNX Runtime.
 */
export async function loadModelsWithPrefetch(models, {
  concurrency = 6,
  fetchModel,
  initialize,
  onReady = () => {}
} = {}) {
  if (!Array.isArray(models)) throw new TypeError('models must be an array');

  if (!Number.isInteger(concurrency) || concurrency < 1)
    throw new RangeError('concurrency must be a positive integer');

  if (typeof fetchModel !== 'function' || typeof initialize !== 'function')
    throw new TypeError('fetchModel and initialize must be functions');

  const windowSize = Math.min(concurrency, models.length);
  const controller = new AbortController();
  const pending = new Map();

  function startDownload(index) {
    if (index >= models.length) return;

    const promise = Promise.resolve().then(() =>
      fetchModel(models[index], controller.signal)
    );

    // A later download might fail before the preceding model finishes its
    // session: prevent an unhandled-rejection event until that index is awaited.
    promise.catch(() => {});

    pending.set(index, promise);
  }

  for (let index = 0; index < windowSize; index++) {
    startDownload(index);
  }

  try {
    for (let index = 0; index < models.length; index++) {
      const model = models[index];

      const downloaded = await pending.get(index);
      pending.delete(index);

      // Open one slot before compiling a session, overlapping network work
      // with CPU/GPU setup. Never run two session compilations concurrently.
      startDownload(index + windowSize);

      const session = await initialize(model, downloaded);

      await onReady(model, session);
    }
  } catch (error) {
    // Stop in-flight fetches if any download or session creation fails.
    controller.abort();
    throw error;
  }
}