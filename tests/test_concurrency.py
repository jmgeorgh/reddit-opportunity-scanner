import threading

import pytest

from scanner.concurrency import parallel_map


def test_parallel_map_yields_in_order_paired_with_inputs():
    assert list(parallel_map(lambda x: x * 2, [3, 1, 2], workers=3)) == [(3, 6), (1, 2), (2, 4)]


def test_parallel_map_hands_back_results_before_the_whole_stage_finishes():
    release = threading.Event()

    def work(x):
        if x == "slow":
            assert release.wait(timeout=5)
        return x

    results = parallel_map(work, ["fast", "slow"], workers=2)
    assert next(results) == ("fast", "fast")  # available while "slow" is still blocked
    release.set()
    assert next(results) == ("slow", "slow")
    with pytest.raises(StopIteration):
        next(results)
