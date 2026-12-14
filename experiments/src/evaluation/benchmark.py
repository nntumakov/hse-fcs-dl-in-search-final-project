from time import perf_counter

import numpy as np


def benchmark(inputs, search, keep=True, sync=None):
    """После прогрева берем медианы p50 и p95 по трем проходам. Выдачи сохраняем с первого прохода при keep=True."""
    for q in list(inputs)[:10]:
        search(inputs[q])
    run, percentiles = {}, []
    for repeat in range(3):
        times = []
        for q, x in inputs.items():
            if sync is not None:
                sync()
            start = perf_counter()
            ranking = search(x)
            if sync is not None:
                sync()
            times.append((perf_counter() - start) * 1000)
            if repeat == 0 and keep:
                run[q] = ranking
        percentiles.append(np.percentile(times, [50, 95]))
    p50, p95 = np.median(percentiles, axis=0)
    return run, dict(p50_ms=float(p50), p95_ms=float(p95))
