"use strict";

const rawLimit = process.env.FPD_STALL_TIMEOUT_MS ?? "";
if (!/^[1-9][0-9]*$/.test(rawLimit)) {
  throw new Error("Fingerprint chunk stall limit is missing or invalid.");
}
const limitMs = Number(rawLimit);
if (!Number.isSafeInteger(limitMs)) {
  throw new Error("Fingerprint chunk stall limit is too large.");
}
const limitSeconds = limitMs / 1000;

const originalGetReader = ReadableStream.prototype.getReader;
ReadableStream.prototype.getReader = function getReaderWithStallGuard(...args) {
  const reader = originalGetReader.apply(this, args);
  let lastChunkAt = null;

  const observe = (result) => {
    if (!result.done && (result.value?.byteLength ?? 0) > 0) {
      lastChunkAt = performance.now();
    }
    return result;
  };

  return {
    get closed() {
      return reader.closed;
    },
    read() {
      if (lastChunkAt === null) {
        return reader.read().then(observe);
      }
      const remainingMs = Math.max(0, lastChunkAt + limitMs - performance.now());
      return new Promise((resolve, reject) => {
        let settled = false;
        let timer;
        const finish = (callback, value) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          callback(value);
        };
        timer = setTimeout(() => {
          if (settled) return;
          settled = true;
          void reader.cancel().catch(() => {});
          reject(new Error(
            `Response stalled: no new data for ${limitSeconds}s (chunk stall limit).`,
          ));
        }, remainingMs);
        reader.read().then(
          (result) => finish(resolve, observe(result)),
          (error) => finish(reject, error),
        );
      });
    },
    cancel(...cancelArgs) {
      return reader.cancel(...cancelArgs);
    },
    releaseLock() {
      return reader.releaseLock();
    },
  };
};
