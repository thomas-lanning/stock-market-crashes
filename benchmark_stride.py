"""Daily stride benchmark"""
from statistics import median
from time import perf_counter, process_time
import tracemalloc

import numpy as np

from gtda.homology import VietorisRipsPersistence
from gtda.time_series import SingleTakensEmbedding, SlidingWindow


def measure(label, run, check):
    """Check a warm-up, three timed runs and a separate allocation pass."""
    reference = run()
    elapsed, cpu = [], []
    for _ in range(3):
        start = perf_counter()
        tick = process_time()
        result = run()
        cpu.append(process_time() - tick)
        elapsed.append(perf_counter() - start)
        check(result, reference)
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    check(result, reference)
    print(f"{label}: wall {median(elapsed)*1000:.2f} ms, "
          f"CPU {median(cpu)*1000:.2f} ms, Python peak {peak/2**20:.2f} MiB")
    return reference


def main():
    returns = np.random.default_rng(42).normal(0, 0.01, 98)
    embedded = SingleTakensEmbedding(
        parameters_type="fixed", dimension=3, time_delay=2, n_jobs=1,
    ).fit_transform(returns)
    dense = None
    for stride in (1, 2, 4):
        windows = SlidingWindow(size=31, stride=stride).fit_transform(embedded)
        model = VietorisRipsPersistence(homology_dimensions=(0, 1), n_jobs=1)
        diagrams = measure(
            f"stride={stride}, {len(windows)} windows",
            lambda: model.fit_transform(windows), np.testing.assert_allclose,
        )
        if dense is None:
            dense = windows, diagrams
            continue
        # SlidingWindow aligns on the last observation. Batch padding can vary.
        reference_windows, reference_diagrams = dense
        start = (len(reference_windows) - 1) % stride
        np.testing.assert_array_equal(windows, reference_windows[start::stride])
        for actual, expected in zip(diagrams, reference_diagrams[start::stride]):
            np.testing.assert_allclose(
                actual[actual[:, 1] > actual[:, 0]],
                expected[expected[:, 1] > expected[:, 0]],
            )


if __name__ == "__main__":
    main()
