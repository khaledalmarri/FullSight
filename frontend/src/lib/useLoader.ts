"use client";

import { useEffect } from "react";

/**
 * Run an async load when `deps` change, and ignore its result if the component
 * unmounted (or the deps changed again) before it resolved.
 *
 * Calling an async loader straight from an effect body leaves a fetch in flight
 * that still calls setState after the component is gone — harmless-looking
 * until a user clicks through pages quickly and a stale response overwrites a
 * newer one. The `cancelled` flag makes the last caller win.
 */
export function useAsyncEffect(
  run: (isCurrent: () => boolean) => Promise<void>,
  deps: React.DependencyList,
) {
  useEffect(() => {
    let cancelled = false;
    void run(() => !cancelled);
    return () => {
      cancelled = true;
    };
    // The caller owns the dependency list, exactly as with useEffect.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}
