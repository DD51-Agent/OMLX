# SPDX-License-Identifier: Apache-2.0
"""Laddered KV growth for the plain ``mlx_lm`` ``KVCache``.

The stock ``mlx_lm.models.cache.KVCache.update_and_fetch`` grows its buffer in
fixed ``step=256`` multiples using ``mx.zeros`` + ``mx.concatenate``. Every time
the sequence crosses a 256-token boundary the *entire* KV is re-allocated and
copied, so a long generation pays a quadratic number of copy bytes.

This patch replaces that growth with the same geometric ``_ladder_capacity``
ladder used by ``patches/kv_roll.reserve_append_room`` (ratio ladder, PR #4030):
the buffer grows to a laddered capacity that leaves spare room, and the old
logical prefix is copied once into the fresh buffer instead of concatenating a
separate spare block. ``KVCache.keys_and_values`` already slices to ``offset``,
so the spare capacity is handled by the logical view with no layout change.

Loop models (``num_loops`` > 1, e.g. Nanbeige4.3-3B-MLX-4bit) allocate one
``KVCache`` per loop-layer (``num_loops * num_layers``), so their growth churn
is multiplied; this patch removes the per-boundary full copy for all of them.

Patch is idempotent and applied in place, so a framework upgrade cannot
silently clobber the logical layout.
"""

import mlx.core as mx
from mlx_lm.models.cache import KVCache


# Global switch: laddered growth is only used when a model opts in via
# set_kv_ladder_allowed(True) (called from apply_post_load_transforms when the
# loaded model is Nanbeige). Everything else keeps the stock 256-step growth.
_kv_ladder_allowed = {"enabled": False}


def set_kv_ladder_allowed(allowed: bool) -> None:
    """Enable/disable laddered KV growth for the currently loaded model."""
    _kv_ladder_allowed["enabled"] = bool(allowed)


def _ladder_capacity(needed: int, step: int, fraction: int = 16) -> int:
    """Geometric capacity ladder (same shape as patches/kv_roll._ladder_capacity).

    Inlined here so this module stays independent of ``kv_roll``, which imports
    the ``omlx.custom_kernels`` package at module scope and is not always
    importable in isolation.
    """
    needed = max(int(needed), 1)
    grain = max(step, (1 << (needed.bit_length() - 1)) // fraction)
    grain = ((grain + step - 1) // step) * step
    return ((needed + 2 * grain - 1) // grain) * grain


def _update_and_fetch(self, keys, values):
    """Laddered-growth ``update_and_fetch`` (geometric spare, no concat copy)."""
    # Not opted-in (or a later model unset the switch): use the stock growth.
    if not _kv_ladder_allowed["enabled"]:
        return _update_and_fetch_original(self, keys, values)
    prev = self.offset
    need = prev + keys.shape[2]
    if self.keys is None or need > self.keys.shape[2]:
        B, n_kv_heads, _, k_head_dim = keys.shape
        v_head_dim = values.shape[3]
        capacity = _ladder_capacity(need, self.step)
        new_k = mx.zeros((B, n_kv_heads, capacity, k_head_dim), keys.dtype)
        new_v = mx.zeros((B, n_kv_heads, capacity, v_head_dim), values.dtype)
        if self.keys is not None and prev > 0:
            # Copy the logical prefix once into the fresh buffer; the spare
            # columns stay zero so keys_and_values slices to offset.
            new_k[..., :prev, :] = self.keys[..., :prev, :]
            new_v[..., :prev, :] = self.values[..., :prev, :]
        self.keys, self.values = new_k, new_v
    self.offset = need
    self.keys[..., prev:need, :] = keys
    self.values[..., prev:need, :] = values
    return self.keys_and_values()


_update_and_fetch_original = None


def apply_kv_ladder_cache_patch() -> bool:
    """Patch the plain ``mlx_lm`` ``KVCache`` in place (idempotent)."""
    if getattr(KVCache, "_omlx_ladder_grown", False):
        return False
    global _update_and_fetch_original
    _update_and_fetch_original = KVCache.update_and_fetch
    KVCache.update_and_fetch = _update_and_fetch
    KVCache._omlx_ladder_grown = True
    return True
