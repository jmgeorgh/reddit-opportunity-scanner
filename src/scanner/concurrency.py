from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def parallel_map(fn: Callable[[T], R], items: Iterable[T], workers: int) -> Iterator[tuple[T, R]]:
    """Run fn over items in a thread pool, yielding (item, result) in input order.

    Results are yielded as soon as they (and every earlier item) are done, so the caller
    can save each one immediately: an interrupted run keeps the work already finished.
    fn must not raise (catch and return an error value instead). With workers=1 it runs
    inline, which keeps tests deterministic.
    """
    items = list(items)
    if workers <= 1:
        for item in items:
            yield item, fn(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, item) for item in items]
        try:
            for item, future in zip(items, futures):
                yield item, future.result()
        finally:
            for future in futures:
                future.cancel()
