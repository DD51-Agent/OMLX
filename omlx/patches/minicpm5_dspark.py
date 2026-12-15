# SPDX-License-Identifier: Apache-2.0
"""MiniCPM5-2B DSpark speculative decoding adaptation (llama backbone).

Single-file adaptation: runs a MiniCPM5-2B-DSpark draft model against a
MiniCPM5-2B target via the oMLX DFlash block-drafter path, keeping upstream
``jundot/omlx`` sources byte-identical.  Monkey-patches
``mlx_vlm.models.llama.language`` (capture/rollback hooks) and extends the
``_DepthController`` with DSpark block-level adaptive feedback (official
``_dflash_next_block_size``), injected through the existing
``make_mtp_depth_controller`` hook.  Idempotent.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

_SEED_GUARDED = "_omlx_dflash_seed_prefill_guarded"

# Marker placed on the patched llama classes so re-apply is a no-op.
_LLAMA_PATCHED = "_omlx_minicpm5_llama_patched"
# Marker on the batch_generator module so the _DepthController extension is
# installed exactly once.
_DEPTH_PATCHED = "_omlx_minicpm5_depth_patched"
# Marker on the attach_drafter wrapper so it is installed exactly once.
_ATTACH_PATCHED = "_omlx_minicpm5_attach_patched"
# Marker for the _post_init_mtp rewrite (distinct from _DEPTH_PATCHED so the
# depth-controller extension and the post_init routing can be installed
# independently).
_POST_INIT_PATCHED = "_omlx_minicpm5_post_init_patched"

# DSpark keeps proposing down to this minimum block width (official default).
_MIN_BLOCK_SIZE = 2


# ---------------------------------------------------------------------------
# 1. llama LanguageModel capture + rollback hooks
# ---------------------------------------------------------------------------
def _patch_llama_language() -> bool:
    """Add speculative hooks (capture/rollback) to mlx-vlm llama.  Idempotent."""
    try:
        import mlx_vlm.models.llama.language as lang
    except Exception as exc:  # pragma: no cover - environment without mlx-vlm
        logger.debug("mlx_vlm llama not importable: %s", exc)
        return False

    if getattr(lang, _LLAMA_PATCHED, False):
        return True

    LlamaModel = lang.LlamaModel
    LanguageModel = lang.LanguageModel
    LanguageModelOutput = lang.LanguageModelOutput

    # --- LlamaModel.__call__: optional per-layer hidden capture ---
    _orig_llama_call = LlamaModel.__call__

    def _llama_call(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
        capture_layer_ids: Optional[list] = None,
        hidden_sink: Optional[list] = None,
    ):
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(inputs)

        if cache is None:
            cache = [None] * len(self.layers)

        _mask_fn = _resolve_attention_mask_fn()
        fa_mask = _mask_fn(h, cache[self.fa_idx])
        if self.swa_idx is not None:
            swa_mask = _mask_fn(
                h, cache[self.swa_idx], window_size=self.sliding_window
            )

        capture_set = set(capture_layer_ids) if capture_layer_ids else set()
        for idx, (layer, c) in enumerate(zip(self.layers, cache)):
            mask = swa_mask if layer.use_sliding else fa_mask
            h = layer(h, mask, cache=c)
            if hidden_sink is not None and idx in capture_set:
                hidden_sink.append(h)
        return self.norm(h)

    # --- LanguageModel.__call__: capture + return_hidden ---
    _orig_lm_call = LanguageModel.__call__

    def _lm_call(
        self,
        inputs: Optional[mx.array] = None,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        capture_layer_ids: Optional[list] = None,
        return_hidden: bool = False,
        hidden_sink: Optional[list] = None,
        **kwargs,
    ) -> LanguageModelOutput:
        if inputs is None:
            inputs = kwargs.get("input_ids")
        if inputs_embeds is None:
            inputs_embeds = input_embeddings

        if capture_layer_ids is not None or return_hidden:
            requested = sorted(set(capture_layer_ids or []))
            sink: list = []
            # qwen3_5 route: run the block-drafter forward inside one
            # ``SpeculativeCacheTransaction`` so a rejected block rolls back
            # through the shared ``cache_state`` machinery instead of a
            # hand-rolled trim loop.  The transaction rides on
            # ``gdn_states`` (llama has no GatedDeltaNet state, so the field
            # is repurposed for the transaction) and ``_call_backbone_impl``
            # / ``_rollback_partial`` commit or abort it.
            transaction = None
            try:
                from mlx_vlm.speculative.cache_state import start_speculative_cache

                transaction = start_speculative_cache(cache or [], inputs.shape[1])
            except Exception:
                transaction = None
            try:
                out = self.model(
                    inputs,
                    cache,
                    inputs_embeds,
                    capture_layer_ids=requested,
                    hidden_sink=sink,
                )
            except BaseException:
                if transaction is not None:
                    transaction.abort()
                raise
            by_layer = dict(zip(requested, sink))
            if self.args.tie_word_embeddings:
                logits = self.model.embed_tokens.as_linear(out)
            else:
                logits = self.lm_head(out)
            # ``[captures..., last]`` convention: the drafter needs each
            # captured layer hidden plus the final (post-norm) hidden, which
            # the batch generator's ``_call_backbone_impl`` uses as the MTP
            # head's pre-norm hidden.  This matches what the official code
            # already expects (``captured = hidden[:-1]``, ``hidden[-1]``).
            return LanguageModelOutput(
                logits=logits,
                hidden_states=[by_layer[i] for i in requested] + [out],
                gdn_states=transaction,
            )

        out = self.model(inputs, cache, inputs_embeds)
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return LanguageModelOutput(logits=out)

    def _as_accepted(accepted):
        """Normalize an accepted count/array to an int32 mx.array."""
        if isinstance(accepted, int):
            return mx.array([accepted], dtype=mx.int32)
        if not isinstance(accepted, mx.array):
            return mx.array(accepted, dtype=mx.int32)
        return accepted

    def _trim_caches(caches, trim):
        """Trim ``trim`` tokens from every non-null KV cache."""
        if trim > 0:
            for cache in caches:
                if cache is not None and hasattr(cache, "trim"):
                    cache.trim(trim)

    # --- rollback hooks (llama has no GatedDeltaNet state) ---
    def _rollback_speculative_cache(
        self,
        caches: list,
        gdn_states: Any,
        accepted: Any,
        block_size: int,
    ) -> int:
        """Roll back a speculative block (transaction path, else trim loop)."""
        try:
            from mlx_vlm.speculative.cache_state import (
                SpeculativeCacheTransaction,
                rollback_speculative_cache as _rollback_transaction,
            )
        except Exception:
            SpeculativeCacheTransaction = ()
            _rollback_transaction = None

        if (
            _rollback_transaction is not None
            and isinstance(gdn_states, SpeculativeCacheTransaction)
        ):
            return _rollback_transaction(caches, gdn_states, accepted, block_size)

        # Fallback (no transaction): plain trim by block rejection.
        del gdn_states
        max_accepted = int(_as_accepted(accepted).max().item())
        _trim_caches(caches, block_size - max_accepted - 1)
        return max_accepted

    def _mtp_partial_rollback(
        self, caches, accepted, num_drafts
    ) -> bool:
        try:
            max_accepted = int(_as_accepted(accepted).max().item())
            _trim_caches(caches, num_drafts - max_accepted)
            return True
        except Exception:
            return False

    # Rebind: the module-level names must be closed over so the patch can be
    # applied after the module is imported (the monkey-patch replaces the
    # class attribute, not the local reference).
    lang.LlamaModel.__call__ = _llama_call
    lang.LanguageModel.__call__ = _lm_call
    lang.LanguageModel.rollback_speculative_cache = _rollback_speculative_cache
    lang.LanguageModel.mtp_partial_rollback = _mtp_partial_rollback
    setattr(lang, _LLAMA_PATCHED, True)
    logger.info("MiniCPM5 llama capture/rollback hooks installed")
    return True


# Forward reference: create_attention_mask imported lazily in _patch_llama_language.
create_attention_mask_fn = None


def _resolve_attention_mask_fn() -> Any:
    global create_attention_mask_fn
    if create_attention_mask_fn is None:
        from mlx_vlm.models.base import create_attention_mask
        create_attention_mask_fn = create_attention_mask
    return create_attention_mask_fn


def make_dspark_depth_controller(depth: int) -> Any:
    """Factory for a DSpark-adaptive ``_DepthController`` (block width = depth+1)."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    block_size = max(2, int(depth))
    logger.info(
        "MiniCPM5 dspark_mode controller CREATED: depth=%s block=%s min=%s",
        depth, block_size, _MIN_BLOCK_SIZE,
    )
    return bg._DepthController(
        depth,
        dspark_mode=True,
        dspark_block_size=block_size,
        dspark_min_block_size=_MIN_BLOCK_SIZE,
    )


def _patch_post_init_mtp() -> bool:
    """Route MiniCPM5 llama cycles to the DSpark controller.

    Rewrites ``_post_init_mtp``'s controller-creation block (inspect + exec)
    so a llama model flagged with ``_omlx_minicpm5_dspark`` gets the
    DSpark-adaptive controller; embedded-DSpark path stays untouched.
    """
    import inspect

    try:
        from omlx.patches.mlx_lm_mtp import batch_generator as bg
    except Exception as exc:  # pragma: no cover
        logger.debug("batch_generator not importable: %s", exc)
        return False

    if getattr(bg, _POST_INIT_PATCHED, False):
        return True

    try:
        src = inspect.getsource(bg._post_init_mtp)
    except (OSError, TypeError) as exc:
        logger.warning("cannot read _post_init_mtp source: %s", exc)
        return False

    # Replace the controller-creation expression so a MiniCPM5 llama model
    # picks the DSpark-adaptive controller.  The marker attribute is set on
    # the model by bind_dspark_drafter(); upstream's _dspark_host stays None
    # for llama so embedded-DSpark paths are never entered.
    old = (
        '            factory = getattr(\n'
        '                _dspark_host(gen_batch.model), "make_mtp_depth_controller", None\n'
        '            )\n'
        '            if factory is None and hasattr(drafter, "depth_controller_factory"):\n'
        '                factory = drafter.depth_controller_factory(gen_batch)\n'
        '            if factory is not None:\n'
        '                state.controller = factory(depth)\n'
        '            else:\n'
        '                state.controller = _DepthController(\n'
        '                    depth,\n'
        '                    marginal_ms=getattr(gen_batch.model, "_omlx_mtp_marginal_ms", None),\n'
        '                    exit_margin=_effective_loop_tax(gen_batch.model),\n'
        '                    seed=getattr(gen_batch.model, "_omlx_mtp_depth_seed", None),\n'
        '                )\n'
        '                try:\n'
        "                    # The next sequence starts from this one's latest estimates.\n"
        '                    gen_batch.model._omlx_mtp_depth_seed = state.controller\n'
        '                except Exception:\n'
        '                    pass\n'
    )
    new = (
        '            factory = getattr(\n'
        '                _dspark_host(gen_batch.model), "make_mtp_depth_controller", None\n'
        '            )\n'
        '            if factory is None:\n'
        '                _m5candidates = [gen_batch.model]\n'
        '                _m5lm = getattr(gen_batch.model, "language_model", None)\n'
        '                if _m5lm is not None and _m5lm is not gen_batch.model:\n'
        '                    _m5candidates.append(_m5lm)\n'
        '                for _m5cand in _m5candidates:\n'
        '                    _m5fac = getattr(\n'
        '                        _m5cand, "_omlx_minicpm5_make_mtp_depth_controller", None\n'
        '                    )\n'
        '                    if _m5fac is not None:\n'
        '                        factory = _m5fac\n'
        '                        break\n'
        '            if factory is not None:\n'
        '                state.controller = factory(depth)\n'
        '            else:\n'
        '                state.controller = _DepthController(\n'
        '                    depth,\n'
        '                    marginal_ms=getattr(gen_batch.model, "_omlx_mtp_marginal_ms", None),\n'
        '                    exit_margin=_effective_loop_tax(gen_batch.model),\n'
        '                    seed=getattr(gen_batch.model, "_omlx_mtp_depth_seed", None),\n'
        '                )\n'
        '                try:\n'
        "                    # The next sequence starts from this one's latest estimates.\n"
        '                    gen_batch.model._omlx_mtp_depth_seed = state.controller\n'
        '                except Exception:\n'
        '                    pass\n'
    )
    if old not in src:
        # Upstream may have shifted indentation/whitespace; fail loud rather
        # than silently shipping a score-based controller.
        logger.warning("_post_init_mtp controller block not found; MiniCPM5 "
                       "will use the score-based controller")
        return False

    src = src.replace(old, new)
    # exec in the batch_generator module namespace so all module-level
    # helpers stay in scope.
    ns = bg.__dict__
    exec(compile(src, "<minicpm5_post_init_mtp>", "exec"), ns)
    setattr(bg, _POST_INIT_PATCHED, True)
    logger.info("MiniCPM5 _post_init_mtp DSpark controller routing installed")
    return True


# ---------------------------------------------------------------------------
# 3. Drafter detection and attachment
# ---------------------------------------------------------------------------
def bundled_dspark_path(model_path) -> Optional[Any]:
    """``<model>/<draft-dir>`` when it holds a MiniCPM5 DSpark drafter."""
    from pathlib import Path
    import json

    path = Path(model_path)
    # MiniCPM5 keeps the DSpark drafter either in a ``dspark`` subdir or as a
    # sibling ``MiniCPM5-2B-DSpark`` directory.  Detect via config.json.
    candidates = [
        path / "dspark",
        path / "DSpark",
        path.parent / (path.name + "-DSpark"),
    ]
    for cand in candidates:
        cfg = cand / "config.json"
        if not cfg.is_file():
            continue
        try:
            config = json.loads(cfg.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        archs = set(config.get("architectures") or ())
        if "Qwen3DSparkModel" in archs or str(config.get("model_type")) == "qwen3":
            if any(cand.glob("*.safetensors")):
                return cand
    return None


def is_dspark_drafter(drafter: Optional[Any]) -> bool:
    """True iff a block drafter carries a Markov head (DSpark)."""
    if drafter is None:
        return False
    markov_head = getattr(getattr(drafter, "model", None), "markov_head", None)
    return markov_head is not None


def bind_dspark_drafter(target_model: Any, drafter: Any) -> None:
    """Mark a llama target as carrying the MiniCPM5 DSpark drafter.

    Called after ``attach_drafter`` so the block-drafter path uses the
    DSpark-adaptive depth controller instead of the score-based one.
    """
    if not is_dspark_drafter(drafter):
        return
    language_model = getattr(target_model, "language_model", target_model)
    # ``attach_drafter`` already set ``_omlx_mtp_chain`` and
    # ``_omlx_mtp_depth = drafter.depth``; we only add the MiniCPM5 marker
    # so ``_post_init_mtp`` routes this model's cycles to the DSpark-adaptive
    # controller instead of the score-based one.
    language_model._omlx_minicpm5_make_mtp_depth_controller = (
        make_dspark_depth_controller
    )
    language_model._omlx_minicpm5_dspark = True
    logger.info(
        "MiniCPM5 DSpark drafter bound to %s (block depth %d)",
        type(target_model).__name__,
        int(getattr(drafter, "depth", 1) or 1),
    )


def _patch_attach_drafter() -> bool:
    """Wrap ``attach_drafter`` to stamp the MiniCPM5 DSpark marker.

    Marks the target's language model with
    ``_omlx_minicpm5_make_mtp_depth_controller`` when the drafter has a
    Markov head, so ``_post_init_mtp`` routes to the DSpark controller.
    """
    try:
        from omlx.speculative.dflash import attach_drafter as _orig_attach
    except Exception as exc:  # pragma: no cover
        logger.debug("speculative.dflash not importable: %s", exc)
        return False

    if getattr(_orig_attach, _ATTACH_PATCHED, False):
        return True

    def _attach(language_model: Any, drafter: Any) -> None:
        _orig_attach(language_model, drafter)
        # The target's language model is what carries the chain markers;
        # wrap the whole target too so the marker is visible to
        # ``_post_init_mtp`` regardless of which object it inspects.
        bind_dspark_drafter(language_model, drafter)

    # Rebind the module function and any consumer that imported it by name
    # (e.g. ``omlx.engine.vlm`` binds ``attach_drafter`` at import time).
    try:
        import omlx.speculative.dflash as _df_mod
        _df_mod.attach_drafter = _attach
    except Exception:
        pass
    try:
        import omlx.engine.vlm as _vlm_mod
        if hasattr(_vlm_mod, "attach_drafter"):
            _vlm_mod.attach_drafter = _attach
    except Exception:
        pass
    setattr(_orig_attach, _ATTACH_PATCHED, True)
    # Mark the wrapper itself too: after the module/consumer rebinds above,
    # a later call re-fetches the *current* binding (this wrapper) rather
    # than the pristine original. Without this marker the guard above
    # misses it and another wrapper layer stacks on top of the previous
    # one on every model reload (the bind log then fires N times).
    # Marking the wrapper makes the guard trip on the next call so the
    # true original is wrapped exactly once per process.
    setattr(_attach, _ATTACH_PATCHED, True)
    logger.info("MiniCPM5 attach_drafter wrapper installed")
    return True


def apply() -> bool:
    """Install every MiniCPM5 DSpark hook.  Idempotent.  Returns active."""
    _resolve_attention_mask_fn()
    seed_ok = _patch_scheduler_seed()
    llama_ok = _patch_llama_language()
    post_ok = _patch_post_init_mtp()
    attach_ok = _patch_attach_drafter()
    return seed_ok and llama_ok and post_ok and attach_ok


def _patch_scheduler_seed() -> bool:
    """Guard ``Scheduler._dflash_seed_prefill`` against N+1 capture lists.

    Slices ``hidden_states`` to the drafter's layer count before seeding
    (runtime wrappers append the head's last-layer hidden).
    """
    try:
        sched = importlib.import_module("omlx.scheduler")
    except Exception:
        return False
    cls = getattr(sched, "Scheduler", None)
    if cls is None or getattr(cls, _SEED_GUARDED, False):
        return True

    def _seed_prefill_guarded(self, request, output, keep_from, position):
        drafter = sched._block_drafter_for(self.model)
        hidden = getattr(output, "hidden_states", None)
        if drafter is None or not hidden:
            return
        ids = list(getattr(drafter, "target_layer_ids", None) or ())
        if ids and len(hidden) > len(ids):
            hidden = hidden[: len(ids)]
        drafter.seed_request(
            request.request_id,
            [layer[:, keep_from :] for layer in hidden],
            position,
        )

    cls._dflash_seed_prefill = _seed_prefill_guarded
    setattr(cls, _SEED_GUARDED, True)
    logger.info("DFlash seed-prefill layer-count guard installed")
    return True


def install_compat() -> bool:
    """Install the capture-convention guards for external-draft llama loads.

    The bundled-drafter gate in utils.model_loading only calls
    :func: when a bundled drafter directory is present; targets that
    load an external dflash_draft_model skip it and would otherwise hit
    the native-vs-wrapper capture convention mismatch.  Idempotent.
    """
    seed_ok = _patch_scheduler_seed()
    llama_ok = _patch_llama_language()
    if seed_ok and llama_ok:
        logger.info(
            "DFlash capture compat installed (seed-prefill guard + llama hooks)"
        )
    return seed_ok and llama_ok


__all__ = [
    "apply",
    "install_compat",
    "bind_dspark_drafter",
    "bundled_dspark_path",
    "is_dspark_drafter",
    "make_dspark_depth_controller",
]
