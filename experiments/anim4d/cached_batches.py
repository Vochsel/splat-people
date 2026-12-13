"""Load the small synchronized grid once. Keep upstream pixel processing and sample order."""

from concurrent.futures import ThreadPoolExecutor

import torch


def batches(
    training_data, sampler, start, end, device, *, batch_size, loader_workers, seed
):
    # The sampler owns the state, including the RNG restored at a checkpoint.
    del seed
    first = torch.from_numpy(training_data.pixels(0))
    if first.dtype != torch.uint8:
        raise ValueError("Expected uint8 RGBA supervision")
    size = len(training_data) * first.numel()
    if (
        torch.device(device).type == "cuda"
        and size > torch.cuda.mem_get_info(device)[0] // 3
    ):
        raise ValueError("Use the upstream streaming loader for a larger scene")
    images = torch.empty(
        (len(training_data), *first.shape), dtype=first.dtype, device=device
    )
    images[0].copy_(first)
    print("Caching", size, "bytes of training images", flush=True)
    # Bound queued CPU results even on Python versions without Executor.map buffersize.
    with ThreadPoolExecutor(max_workers=max(1, loader_workers)) as pool:
        for base in range(1, len(images), 32):
            block = range(base, min(base + 32, len(images)))
            for i, frame in zip(
                block, pool.map(training_data.pixels, block), strict=True
            ):
                images[i].copy_(torch.from_numpy(frame), non_blocking=True)
    print("Cached", len(images), "views", flush=True)
    for step in range(start, end):
        ids = sampler.next(batch_size, step)
        yield images[ids].float().div_(255), ids


def planned_cache(data, plan, device, workers=32):
    """Cache only the image IDs a fixed ablation plan will actually request."""
    from concurrent.futures import as_completed

    ids = sorted({i for row, _ in plan for i in row})
    lookup = {v: k for k, v in enumerate(ids)}
    sample = torch.from_numpy(data.pixels(ids[0]))
    if sample.dtype != torch.uint8:
        raise ValueError("Expected uint8 targets")
    cache = torch.empty((len(ids), *sample.shape), dtype=sample.dtype, device=device)
    cache[0].copy_(sample)
    print("Caching selected views", len(ids), "of", len(data), flush=True)
    # Avoid a straggler bottleneck on high-latency volume reads. Bound the
    # number of decoded images in flight, including the completed futures.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(1, len(ids), 4 * workers):
            chunk = ids[start : start + 4 * workers]
            pending = {pool.submit(data.pixels, i): lookup[i] for i in chunk}
            for task in as_completed(pending):
                cache[pending.pop(task)].copy_(
                    torch.from_numpy(task.result()), non_blocking=True
                )
            print(
                "Cached", min(start + len(chunk), len(ids)), "of", len(ids), flush=True
            )
    for indices, _ in plan:
        yield cache[[lookup[i] for i in indices]].float().div_(255), indices
