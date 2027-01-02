# Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Stateless layout policy. All decisions use launch metadata, never tensor values.
An identical CUDA graph signature always gives the same launch topology.
"""

import torch


def tail_tiles(rows, heads, sms, *, tile=192, minimum=1, balance=False):
    """Split a partial wave only if all of its children fit in one wave.

    192-row and 128-row parents consume a full SM. Each 64-row child
    preserves the parent's visit order. Avoid moving a full parent wave
    into a slower child launch, including when a head group straddles it.
    """
    tiles = (rows + tile - 1) // tile
    if tiles <= minimum or heads <= 0 or sms <= 0:
        return 0
    waves = (tiles * heads - 1) // sms
    main = waves * sms // heads
    if main < minimum or main >= tiles:
        return 0
    children = (rows - main * tile + 63) // 64
    if children * heads > sms:
        return 0
    if balance:
        # Count whole query tiles in the last parent wave only. Moving
        # one to the tail removes one block per head and adds tile/64
        # children. Leave one block of slack per move for the extra KV
        # reads. Neither launch gains a wave or changes its key order.
        last = ((main * heads - 1) % sms + 1) // heads
        gap_per_move = 1 + tile // 64
        extra = max(0, (last - children) // (gap_per_move + 1))
        main = max(minimum, main - extra)
    return tiles - main


def grouped_rows(rows, heads, first, sms):
    """Use a smaller grid tile when the entire call still fits in one wave."""
    if (rows + 63) // 64 * heads <= sms:
        return 64
    # 128 is not a divisor of 192. A query range crossing a change of
    # diagonal could change its key order, and with it the rounding.
    if (rows + 127) // 128 * heads <= sms and first % 4096 + (rows - 1) // 192 * 192 < 4096:
        return 128
    return 192


def winner(device, kind, *args):
    """Kernel family decision for eligible calls. Dimensions only set limits and wave occupancy."""
    if device.type != "cuda":
        return 0
    if kind == "short":
        q, k, h = args[:3]
        return int(0 < max(q, k) <= 64 and min(q, k, h) > 0)
    if kind == "bucket":
        rows, h, prefix = args
        return int(rows % 128 == 0 and 0 < prefix <= 512 and h > 0)
    if kind in ("precise", "valid", "repeat4"):
        rows, keys, h, kv = args[:4]
        if min(rows, keys, h, kv) <= 0 or h % kv:
            return 0
        if kind == "precise":
            return int(h > kv and keys >= 128)
        return int(kind == "valid" or keys <= 4096)
    if kind == "grouped":
        rows, keys, h, kv, first, sink = args
        if min(h, kv) <= 0 or h % kv or keys < 8192:
            return 0
        return tail_tiles(rows, h, torch.cuda.get_device_properties(device).multi_processor_count, balance=True)
    if kind == "dense":
        layout, prefix, rows, h, dim, recycle = args
        tile = 128 if dim == 256 else 192
        return tail_tiles(
            rows,
            h,
            torch.cuda.get_device_properties(device).multi_processor_count,
            tile=tile,
            minimum=4 if layout == "joint" else 1,
        )
    if kind == "single":
        layout, dim = args
        return int(dim == 128 and layout in ("prefix", "image", "video"))
    if kind == "balanced":
        rows, keys, h, kv, dim = args
        return int(
            dim == 128 and 0 < h == kv <= 65535 and min(rows, keys) >= 2048 and max(rows * 2, keys) * h * dim < 2**31
        )
    if kind == "fused_padding":
        rows, keys, h, kv, dim, mode, gran = args
        if min(rows, keys, h, kv) <= 0 or rows < 2048 or h % kv or max(rows, keys) * h * dim >= 2**31:
            return 0
        if gran == "per_block":
            return int(dim in (64, 128) and mode in ("masked", "repeated"))
        return int(
            mode == "repeated"
            and dim == 128
            and h == kv
            and keys % 64 == 0
            and keys <= 4096
            and gran in ("per_warp", "per_thread")
        )
    return 0
