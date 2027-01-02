# Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Public attention entry points.

sageattn(..., precision="precise")   SageAttention 2 accuracy (INT8 scores, FP8 values). On GeForce Blackwell the SageGP kernel.
sageattn(..., precision="adaptive")  GeForce Blackwell: each head keeps the score and value widths its activations need within an
                                     error budget (part of the scores in NVFP4). Elsewhere: precise.
sageattn_fast(...)                   GeForce Blackwell: dense NVFP4 scores and FP4 probabilities and values.
                                     Calls it cannot serve run adaptive, then precise.
sageattn3_blackwell(...)             sageattn_fast with SageAttention 3's signature (HND tensors).

The SM120 kernels serve forward, non-causal, unmasked BF16 attention with the default softmax scale on equal-length Q and K
(head width 128, or 256 for adaptive and fast). Explicit right padding routes to the CUDA or Triton kernels in padding.py.
Other calls run SageAttention 2 (the sageattention package of this distribution).
"""
import torch

try:
    from .sm120 import dense as _dense, fast as _fast, routed as _routed, wide as _wide
    from .sm120.common import supported as _supported
except ImportError:  # a Triton without the features of the SM120 packers
    _dense = None

PRECISIONS = ("precise", "adaptive", "fast")


def _sm120_mode(q, k, v, tensor_layout, is_causal, sm_scale, return_lse, mode, conditioning=None):
    """The SM120 kernel that serves this call in this mode ("precise", "adaptive" or "fast"), else None."""
    if (_dense is not None and mode == "fast" and conditioning is None and tensor_layout in ("HND", "NHD")
            and not is_causal and not return_lse and q.ndim == k.ndim == v.ndim == 4 and q.size(3) in (128, 256)
            and sm_scale in (None, q.size(3)**-0.5) and (q.shape != k.shape or q.size(3) == 256)
            and q.is_cuda and torch.cuda.get_device_capability(q.device)[0] in (8, 9, 12)):
        from .sm120.calibrated import direct_kernel
        args = (q, k, v) if tensor_layout == "NHD" else (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        kernel = direct_kernel(*args)
        if kernel is not None:
            return kernel
    if (_dense is None or is_causal or return_lse or tensor_layout not in ("HND", "NHD") or q.ndim != 4
            or not (q.shape == k.shape == v.shape) or not (q.dtype == k.dtype == v.dtype == torch.bfloat16)
            or not (q.device == k.device == v.device) or not _supported(q.device, q.dtype)):
        return None
    batch, heads, tokens, dim = q.shape if tensor_layout == "HND" else (q.size(0), q.size(2), q.size(1), q.size(3))
    if sm_scale is not None and sm_scale != dim ** -0.5:
        return None
    if mode == "fast" and batch > 0:
        if tensor_layout == "HND":
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if batch == 1:
            dense_fp4 = _fast.can_use_dense_fp4(q, k, v, conditioning)
        else:
            dense_fp4 = all(x.is_contiguous() for x in (q, k, v)) and _fast.can_use_dense_fp4(q[:1], k[:1], v[:1], conditioning)
        if dense_fp4:
            return "dense_fp4"
    if dim == 256:
        return "wide" if mode != "precise" and _wide.eligible(1, tokens, tokens, heads, heads, dim, q.dtype) else None
    if mode == "fast" and _fast.eligible(q.device, q.dtype, 1, tokens, tokens, heads, heads, dim):
        return "fast"
    if mode != "precise" and _routed.eligible(q.device, q.dtype, 1, tokens, tokens, heads, heads, dim):
        return "adaptive"
    return "precise" if _dense.eligible(1, tokens, tokens, heads, heads, dim, q.dtype) else None


def _sm120_attention(q, k, v, tensor_layout, kernel, conditioning=None):
    if kernel in ("dense_fp4", "balanced", "ranked", "wide_owned") and tensor_layout == "HND":
        # A view of NHD storage can use the native path without materializing any projections.
        return _sm120_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                "NHD", kernel, conditioning).transpose(1, 2)
    if kernel == "wide_owned":
        return _wide.attention_owned([q, k, v], recycle_q=False, packed_output=True)
    if kernel in ("ranked", "balanced"):
        from .sm120 import calibrated
        return calibrated.ranked(q, k, v) if kernel == "ranked" else calibrated.balanced(q, k, v)
    if kernel == "dense_fp4" and q.size(0) == 1:
        return _fast._run_dense_fp4(q, k, v, None, conditioning)
    nhd = (lambda x: x) if tensor_layout == "NHD" else (lambda x: x.transpose(1, 2))
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    view = nhd(out)
    q, k, v = nhd(q), nhd(k), nhd(v)
    for i in range(q.size(0)):
        inputs = [q[i:i + 1], k[i:i + 1], v[i:i + 1]]
        if kernel == "dense_fp4":
            _fast._run_dense_fp4(*inputs, view[i:i + 1], conditioning)
        elif kernel == "wide":
            view[i:i + 1].copy_(_wide.attention_owned(inputs, recycle_q=False))
        elif kernel == "fast":
            _fast._legacy_attention_owned(inputs, recycle_q=False, out=view[i:i + 1])
        elif kernel == "adaptive":
            _routed.attention_owned(inputs, recycle_q=False, out=view[i:i + 1])
        else:
            _dense.attention_owned(inputs, recycle_q=False, out=view[i:i + 1], int8_scores=True)
    return out


def _attention(q, k, v, tensor_layout, is_causal, sm_scale, return_lse, mode, valid_lengths=None, padding_mode=None,
               conditioning=None, **kwargs):
    if valid_lengths is not None or padding_mode is not None:
        from . import padding
        if kwargs.get('attn_mask') is not None or kwargs.keys() - {'attn_mask'}:
            raise ValueError('Padding cannot be combined with a mask or extra attention options')
        kind = padding.kernel_for(q, k, v, tensor_layout, valid_lengths, padding_mode, is_causal, sm_scale, return_lse)
        return padding.attention(q, k, v, tensor_layout, valid_lengths, padding_mode, kind)
    if mode == "fast" and kwargs.get("attn_mask") is not None:
        raise ValueError("sageattn_fast does not take a mask")
    kernel = _sm120_mode(q, k, v, tensor_layout, is_causal, sm_scale, return_lse, mode, conditioning)
    if kernel is not None:
        return _sm120_attention(q, k, v, tensor_layout, kernel, conditioning)
    from sageattention import sageattn as _sage2
    return _sage2(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, sm_scale=sm_scale, return_lse=return_lse, **kwargs)


def sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, return_lse=False, precision="precise", *,
             valid_lengths=None, padding_mode=None, **kwargs):
    """SageAttention 2's sageattn with a precision choice: "precise" (default) or "adaptive". q, k, v: (batch, heads, tokens, dim)
    for tensor_layout "HND", (batch, tokens, heads, dim) for "NHD". For right padding pass valid_lengths (one CUDA int32
    per batch item) and padding_mode="masked" to exclude the suffix or "repeated" to count identical projected K/V rows."""
    if precision not in ("precise", "adaptive"):
        raise ValueError(f"precision must be 'precise' or 'adaptive', not {precision!r} (sageattn_fast runs the fast mode)")
    return _attention(q, k, v, tensor_layout, is_causal, sm_scale, return_lse, precision,
                      valid_lengths, padding_mode, **kwargs)


def sageattn_fast(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, return_lse=False, *,
                  valid_lengths=None, padding_mode=None, conditioning=None, **kwargs):
    """Sage3 GP. Contiguous NHD self-attention uses the dense FP4 kernel when available.

    Optional conditioning=(layout, rows) identifies a joint prefix, short prefix, suffix,
    wide-head prefix, or unconditioned image/video sequence. All keys participate.
    """
    return _attention(q, k, v, tensor_layout, is_causal, sm_scale, return_lse, "fast",
                      valid_lengths, padding_mode, conditioning, **kwargs)


def sageattn3_blackwell(q, k, v, attn_mask=None, is_causal=False, per_block_mean=True, **kwargs):
    """Drop-in for SageAttention 3's sageattn3_blackwell: (batch, heads, tokens, dim) tensors."""
    if attn_mask is not None:
        raise ValueError("sageattn3_blackwell does not take a mask")
    return sageattn_fast(q, k, v, tensor_layout="HND", is_causal=is_causal,
                         valid_lengths=kwargs.get('valid_lengths'), padding_mode=kwargs.get('padding_mode'),
                         conditioning=kwargs.get('conditioning'))


def kernel_for(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, return_lse=False, precision="precise", *,
               valid_lengths=None, padding_mode=None, conditioning=None):
    """Report the selected kernel, including balanced, ranked and wide_owned layouts."""
    if valid_lengths is not None or padding_mode is not None:
        from . import padding
        return padding.kernel_for(q, k, v, tensor_layout, valid_lengths, padding_mode, is_causal, sm_scale, return_lse)
    return _sm120_mode(q, k, v, tensor_layout, is_causal, sm_scale, return_lse, precision, conditioning) or "sageattention"
