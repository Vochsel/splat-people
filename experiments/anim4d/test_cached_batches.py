"""CPU sequence check, including an uneven batch and an epoch boundary."""

from importlib.util import find_spec
from unittest import SkipTest

if not find_spec("torch"):
    raise SkipTest("Requires torch")

import numpy as np
import torch
from cached_batches import batches, planned_cache


class Grid:
    def __len__(self):
        return 41

    def pixels(self, i):
        return np.full((4, 2, 3), (i * 3) % 256, dtype=np.uint8)


class Order:
    def next(self, count, step):
        first = (step % 11) * count
        return list(range(first, min(first + count, 41)))


def test_cached():
    grid = Grid()
    stream = batches(
        grid, Order(), 7, 24, "cpu", batch_size=4, loader_workers=2, seed=17
    )
    for step, (actual, indices) in zip(range(7, 24), stream, strict=True):
        assert indices == Order().next(4, step)
        reference = (
            torch.from_numpy(np.stack([grid.pixels(i) for i in indices]))
            .float()
            .div_(255)
        )
        assert torch.equal(actual, reference)


def test_planned_cache():
    class CountingGrid(Grid):
        def __init__(self):
            self.calls = []

        def pixels(self, index):
            self.calls.append(index)
            return super().pixels(index)

    grid = CountingGrid()
    ids = [[7, 15, 7, 0], [4, 39], [5, 2, 33], [39]]
    plan = [(row, None) for row in ids]
    stream = planned_cache(grid, plan, "cpu", workers=1)
    for (batch, actual), expected in zip(stream, ids, strict=True):
        assert expected == actual
        reference = np.stack([Grid().pixels(i) for i in actual])
        assert torch.equal(batch, torch.from_numpy(reference).float().div_(255))
    assert sorted(grid.calls) == sorted({i for row in ids for i in row})


if __name__ == "__main__":
    test_planned_cache()
    test_cached()
