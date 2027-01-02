# SageGP

**SageAttention for the GPU Poor.** SageGP is SageAttention 2 for every NVIDIA GPU it supports, plus three attention modes for GeForce
Blackwell (RTX 50xx): a faster **Precise** mode, an **Adaptive** mode, and a **Fast** mode that runs at SageAttention 3's speed with a
fraction of its error.

SageGP was built for [**WanGP**](https://github.com/deepbeepmeep/Wan2GP), the open-source video, image and audio generator for the GPU
Poor. WanGP shows the full integration: kernels fused with the q / k norms and rotary embeddings, the query packed in place, attention
split by groups of heads to lower peak VRAM, CUDA graphs, and the first denoising step in Precise. If you want these kernels at work
without writing any code, [try WanGP](https://github.com/deepbeepmeep/Wan2GP).

> This repository is a fork of [SageAttention](https://github.com/thu-ml/SageAttention), including the Windows and stable-ABI work of
> [woct0rdho's SageAttention](https://github.com/woct0rdho/SageAttention). The original README, with the papers and their citations, is
> [README_SageAttention.md](README_SageAttention.md).

## Attention modes

| Mode | GPUs | What it does |
|------|------|--------------|
| `sageattn(..., precision="precise")` (default) | all | SageAttention 2: INT8 scores, FP8 values. On RTX 50xx, SageGP's INT8 kernel in a faster schedule (about 8 % faster on long sequences) at about SageAttention 2's error. |
| `sageattn(..., precision="adaptive")` | RTX 50xx | Each head keeps the score and value widths its current activations need within an error budget: part of the scores in NVFP4, part of the values dropped when they carry nothing. The speed depends on the content. |
| `sageattn_fast(...)` / `sageattn3_blackwell(...)` | RTX 50xx | Sage3 GP uses error-feedback NVFP4 scores. The dense FP4 kernel uses Sol-Exp and FP4 probability/value products. The previous Fast kernel with FP8 values remains available for other layouts. |

Calls the RTX 50xx kernels do not serve run SageAttention 2, so every function accepts any call `sageattention.sageattn` accepts. Fast
hands the calls it cannot serve to Adaptive, then to Precise.

### Dense Sage3 GP

Both SageGP wheels include the dense FP4 kernels for SM120a and SM121a.
For contiguous BF16 NHD self-attention over 8192 tokens with 128 channels per head,
`sageattn_fast(q, k, v, tensor_layout="NHD")` selects the dense FP4 kernel automatically.
Use `kernel_for(q, k, v, tensor_layout="NHD", precision="fast")` to check for `"dense_fp4"`.
HND views backed by contiguous NHD storage work too. Head-major inputs retain
the strided fallback to avoid layout copies. The same optional `conditioning=(layout, rows)`
argument works for both calls.
Use `("video", 0)` or `("image", 0)` for a single stream, `("joint", n)` for
a joint video prefix of 1–512 tokens, `("prefix", n)` for a short prefix of
1–64 tokens, `("suffix", n)` for up to 128 trailing text tokens and
`("wide", n)` for 256-channel heads with 1–64 prefix tokens. The span guides
quantization and correction. The call stays dense. Masks and cached unequal-length
queries require a different attention path. Without the matching native images,
Fast retains its previous implementation.

### Measured

The Fast column below describes the earlier FP8-value kernel.

Error against an FP32 reference (relative RMS) and time per call relative to SageAttention 2, on real self-attention inputs captured
from video generations, on a GeForce RTX 50-series GPU:

| Inputs | SageAttention 2 | SageGP Precise | SageGP Adaptive | SageGP Fast | SageAttention 3 |
|--------|-----------------|----------------|-----------------|-------------|-----------------|
| LTX-2.5, 27,280 tokens, 32 heads | 1.43 %, 1.00x | 1.48 %, 1.05x | 3.49 %, 1.00x | 4.27 %, 1.19x | 8.09 %, 1.20x |
| MiniMax H3, 64,391 tokens, 56 heads | 1.76 %, 1.00x | 1.77 %, 1.10x | 3.29 %, 1.26x | 6.43 %, 1.28x | 10.46 %, 1.28x |
| Wan 2.2, 75,600 tokens, 40 heads | 1.07 %, 1.00x | 1.09 %, 1.09x | 3.41 %, 1.18x | 5.66 %, 1.29x | 8.29 %, 1.32x |

## Installation

SageGP contains the `sageattention` package (SageAttention 2.2 and its CUDA kernels) and the `sagegp` package. It replaces SageAttention:
uninstall `sageattention` first.

```
pip uninstall -y sageattention
# Windows
pip install https://github.com/deepbeepmeep/SageGP/releases/download/v1.0.10/sagegp-1.0.10+cu130torch2.10.0andhigher-cp310-abi3-win_amd64.whl
# Linux (glibc 2.28 or newer)
pip install https://github.com/deepbeepmeep/SageGP/releases/download/v1.0.10/sagegp-1.0.10+cu130torch2.10.0andhigher-cp310-abi3-linux_x86_64.whl
```

The wheels work with any Python from 3.10 and PyTorch 2.10 or newer built for CUDA 13 (PyTorch's stable ABI), on GPUs from the RTX 30
series (Ampere: 8.0, 8.6; Ada: 8.9; Hopper: 9.0; Blackwell: 10.0, 12.0, 12.1).

To build from source (CUDA toolkit 12.8 or newer, PyTorch installed):

```
git clone https://github.com/deepbeepmeep/SageGP
cd SageGP
pip install . --no-build-isolation
```

For a multi-GPU distribution, set `TORCH_CUDA_ARCH_LIST` before building. The CUDA 13 build uses
`8.0 8.9 9.0 10.0 10.3 12.0 12.1`. Include 10.3 explicitly for B300. Use a toolkit that lists each
target in `nvcc --list-gpu-code`. Older wheels without the 10.3 image or Hopper padding operator need a rebuild.

The RTX 50xx kernels are prebuilt (`sagegp/sm120/cubins`) and need no compiler. They need PyTorch 2.10 or newer and Triton 3.6 or newer
(`triton-windows` on Windows). The scripts that rebuild them are in `csrc/sm120`.

## Usage

```python
import torch
from sagegp import sageattn, sageattn_fast, sageattn3_blackwell

q = torch.randn(1, 24, 32768, 128, dtype=torch.bfloat16, device="cuda")  # (batch, heads, tokens, dim): "HND"
k, v = torch.randn_like(q), torch.randn_like(q)

with torch.inference_mode():
    out = sageattn(q, k, v)                           # precise (SageAttention 2's accuracy)
    out = sageattn(q, k, v, precision="adaptive")     # per-head widths within an error budget
    out = sageattn_fast(q, k, v)                      # every score in NVFP4
    out = sageattn3_blackwell(q, k, v)                # the same with SageAttention 3's signature
    out = sageattn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), tensor_layout="NHD")
```

`sageattn` keeps the signature of `sageattention.sageattn` (`tensor_layout`, `is_causal`, `sm_scale`, `return_lse`, ...) and adds
`precision`. `sagegp.kernel_for(q, k, v, ...)` tells which kernel a call would run. Existing code that imports `sageattention` keeps
working unchanged.

### Right-padded attention

Pass the prefix length **before** padding. Use a contiguous CUDA int32 vector of shape `(batch,)` on the same device as Q.
Both modes keep the physical shapes and scale strides fixed. Update the length tensor in place for CUDA graph replay.

```python
# q, k and v use NHD layout here, with 512 physical keys per sample.
lengths = torch.tensor([32], device=q.device, dtype=torch.int32)
out = sagegp.sageattn(q, k, v, tensor_layout="NHD", valid_lengths=lengths, padding_mode="repeated")
```

- **`repeated`** counts every suffix row, including its contribution to the softmax denominator. The caller guarantees
  identical projected K and V rows within each tail, after all positional operations. With 32 real keys above, all 480
  copies still contribute. The kernel keeps the mixed quantization tile and reuses the products of complete identical tiles.
- **`masked`** excludes the suffix and returns zero for an empty prefix. It clears ignored inputs before packing so they
  cannot affect quantization. Choose it only when these keys are excluded by the model.

The padding modes take noncausal FP16 or BF16 attention with default scale, 64 or 128 channels, no additional mask and no
LSE output. Lengths are clamped to the physical bank. HND, NHD and grouped query attention are supported.
Precise, Adaptive and Fast use the same padding kernels. `kernel_for` returns `padding_fp8` on Hopper (SM90) and
Blackwell SM100/103, including partial final tiles, and on Ada and GeForce Blackwell for multiples of 64.
Other layouts use `padding_triton` with INT8 Q/K and FP16 values.
The latter also works with the Turing SageAttention 1 stack and Triton 3.2. Warm up before capture. The kernel depends
on the mode and physical layout, while the length values stay on the GPU. Plain calls keep the existing dispatch.

For staged self-attention with zero padded projections, WanGP's attention kit accepts `right_padded=True`
and a boolean prefix mask of shape `(batch, 1, tokens)`. The Triton path uses `padding.masked_per_block`
with that contiguous mask and the existing Sage1 or Sage2 packed tensors. It skips whole unused key tiles
and masks the final partial tile. The mask stays on the GPU and changing its contents can reuse the same graph.

For a projected text cache, `padding.store_compact` trims **after** quantization. Keep the original scales.
For capacity C (a multiple of 16 at least as large as the valid prefix), retain C+2 INT8 K rows (C+5 with Ada or Hopper per-thread scales) and C+16
FP8 V columns or C+1 FP16 V rows. Pass `logical_keys` equal to the original length to `padding.fp8` or
`padding.per_block`. The additional K codes preserve the mixed tile and the first completely padded tile. The original
length must be a multiple of 64 with at least two fully repeated tiles after C on the 64-row paths.
Hopper uses multiples of 128, at least 256 keys and C at most 128. Keep lengths within the
chosen capacity on replay and select a different bank outside capture for a longer prompt.
For many queries with a one-tile prefix, FP8 attention stages two ordinary 64-row tiles once
per call. This temporary storage is independent of query length and is reused across layers.

Hopper uses the dense kernel's 64-query by 128-key WGMMA tiles, FP32 accumulation and E4M3 values scaled to 448.
It expands compact codes into two temporary 128-row tiles. Repeated interior tiles share a product and keep the
FP32 additions in order. The final tile keeps its own rounding. Build this operator with `_qattn_sm90` in setup.py.
Ada and GeForce CUDA images are built by `csrc/sm89/build_padding.py` from the pinned SageAttention headers.
SM100 and SM103 share a native `tcgen05.mma` FP8 kernel for dense and padded attention.
They use per-warp Q/K packing, FP16 tile accumulators and FP32 outer accumulation.
Rebuild the images before packaging with `python csrc/sm100/build.py --ptxas /path/to/cuda-13/bin/ptxas`
using Triton 3.6. The build checks that Triton emitted the native FP8 instruction.

### When the RTX 50xx kernels apply

- inference only (no autograd), outside `torch.compile`;
- BF16 inputs, non-causal, no mask, the default softmax scale, queries and keys of the same length;
- 128 channels per head (256 for Adaptive and Fast); Adaptive and Fast from 8,193 tokens, Precise from 2,048.

Other calls run SageAttention 2.

### Layout selection in the source build

The shared selector in `sagegp.routes` uses head width and grouping, mask or padding semantics,
conditioning order, precision, and the number of thread blocks that fit on the device. It needs no
per-resolution profile. Benchmark reports under `sagegp_layout_reports` are offline diagnostics.
The selector reads no live CUDA scalar. Sinks, valid lengths and channel decisions remain on the device.

* The grouped FP4 paths use 64, 128 or 192 query rows per block. The 128-row grid requires a single
  diagonal band. Full waves of 192-row blocks can use a separate 64-row final wave. An active sink
  pilot keeps its own launch topology. For long sequences with mixed sink strengths, the pilot
  also estimates the retry cost per query head. Heads can share a grid while accumulating either
  the full denominator or a lower bound. If that bound cannot certify all BF16 output bits,
  the affected rows replay with the full sum. All counters reset on each CUDA graph replay.
* In Fast mode, `kernel_for` may report `balanced` for direct rectangular 128-channel attention
  on GeForce Blackwell or `wide_owned` for 256-channel heads. The latter packs Q alongside K for 144-channel mixed scores
  and into the output for full 256-channel scores. Both preserve the original arithmetic. On CC 8.x and 9.0,
  `ranked` uses INT8 score tiles and FP16 values for eligible 256-channel inputs.
* WanGP uses the same policy for its staged Sage2 calls. The per-block and per-thread packers
  retain the backend's scale layout. The grouped correction consumes a base-2 LSE and uses
  natural logs for the sink mass. The native FP4 kernels require SM120a or SM121a.

### CUDA graphs

The kernels can be recorded in CUDA graphs. A few constant tensors (a rotation matrix) are created once per device and read at a fixed
address: an application whose graph manager recycles memory between captures registers them through a hook:

```python
import sagegp.hooks
sagegp.hooks.register_constant = my_graph_manager.register_constant  # returns the tensor the kernels will read
sagegp.hooks.notice = lambda operation: print("kernel:", operation)   # optional: log the optional routes taken
```

### Last-wave split (1.0.1, Fast and Adaptive in 1.0.2)

A launch over few heads (attention computed head group by head group to save VRAM) often ends on a part-filled wave: its last query
blocks run while most of the GPU waits. SageGP can run those blocks over ranges of the keys instead, each range writing its normalized
output and log2-sum-exp, merged in FP32 in a fixed order (deterministic): the full waves run the unchanged kernel. It pays where the
last wave is part-filled (one to four heads of a long sequence: 4 to 19 % faster for the RTX 50xx Precise
kernel, 3 to 20 % for Fast, 2 to 16 % for Adaptive's kernels at 50k tokens) and does nothing otherwise. Kernels: RTX 50xx Precise, Fast
and Adaptive (every routed variant, the TMA ones included; `sagegp.sm120.dense.SPLIT_KEYS = True`), SageAttention 2's SM89 kernel
(`sagegp.sm89.split.attention`) and its Triton per-block kernel (`sagegp.triton_split`), with the plan and merge in
`sagegp.split_merge` (CUDA and ROCm occupancy queries). Off by default.

## How it works

The Precise, Adaptive and FP8-value Fast kernels share one CUDA kernel family, built from SageAttention 2.2's SM89 attention template (`csrc/sm120`): INT8 /
NVFP4 Q.K on the tensor cores, an FP32 online softmax, FP8 (E4M3) P.V with SageAttention's two-level accumulation, per-channel value
scales applied in the epilogue. They are compiled once for `sm_120a` and shipped as cubins that PyTorch loads at run time, so installing
SageGP needs no compiler. The packing kernels around them are Triton kernels (`sagegp/sm120`). Every launch runs on PyTorch's current
stream and every decision (which head takes which format) stays on the GPU, with no synchronization with the host, so whole models
can be recorded in CUDA graphs.

### Precise: SageAttention 2 arithmetic in a faster schedule

- **Same quantization as SageAttention 2**: Q to INT8 per 32 rows, K centred on its mean and quantized per 64 rows, V to FP8 per channel.
  The error stays at SageAttention 2's (1.09 % against 1.07 % on Wan 2.2 inputs, 1.77 % against 1.76 % on MiniMax H3).
- **Dense kernel**: a single kernel for the whole sequence instead of SageAttention's general entry point; the packed query can be read
  from strided rows (for example the very rows of a projection), and the output written back to strided rows.
- **P.V by value fragment**: SageAttention computes P.V for a 64-key tile with all its FP16 accumulators alive across 64 products. SageGP
  issues the products one 16-channel value fragment per basic block: each FP16 accumulator lives for 8 products instead of 64, its
  conversion to FP32 overlaps the next fragment's products, and the V fragments are read two fragments ahead. Every accumulator receives
  the same products in the same order, so the output is bit-identical to the plain schedule.
- **Staggered blocks**: the two thread blocks that share a multiprocessor start (and end) 700 cycles apart, so that their tensor-core
  phases interleave instead of competing.

Together these make a long-sequence call 5 to 10 % faster than SageAttention 2.2 on an RTX 50-series GPU.

### Adaptive: a per-head format chosen on the activations

- **Channel ranking**: each head ranks its 128 score channels by their energy on sampled K rows (weighted by the queries' energy when they
  are available), after centring K. The same permutation packs Q and K, so it costs nothing in Q.K.
- **Score widths**: a head keeps 32, 64 or 128 INT8 channels, or 64 INT8 channels plus 64 channels in NVFP4 (E2M1 values with one E4M3
  scale per 16 channels), read by the kernel in the same pass. Value widths of 32, 64, 96 or 128 channels are taken in a ranked basis
  of the values fitted on sampled rows; the discarded components are fitted on pilot queries.
- **Selection**: pilot queries attend to sampled keys in every candidate format; the cheapest format per head whose estimated output
  error, measured on held-out queries, keeps the whole launch within a 3.2 % budget wins. A selector kernel makes the choice on the GPU
  and the attention kernel reads it per head, so no synchronization with the host is needed.
- **Joint tiles**: for 48K to 131K tokens, K and V are packed into one tiled buffer that the kernel loads with TMA (the
  Blackwell tensor memory accelerator).

### Fast: full NVFP4 scores with error feedback

SageAttention 3 also computes the scores in NVFP4 (twice the INT8 tensor-core rate), but rounds each 16-channel block independently.
SageGP keeps the same speed and packs Q and K so that the score error is 50 to 70 % of SageAttention 3's:

- **Rotation**: Q and the centred K are multiplied by one signed Hadamard matrix (Sylvester order, fixed random signs), which is exact in
  Q.K and spreads outlier channels over all channels before rounding.
- **Error feedback in the partner's metric**: each 16-channel block of a row is rounded to NVFP4, then its rounding error is spread over
  the later channels of the same row through the matrix that minimizes the error of the score, measured with the second moments of the
  other operand (the keys' rounding is weighted by the queries' statistics when the queries are available, and conversely), as GPTQ
  does for weights. The second moments
  come from 1,024 sampled rows, with 2 % damping.
- **Graph-safe linear algebra**: the spread matrices are computed with Newton-Schulz inverses and Schur downdates in a Triton kernel (FP16
  products, FP32 accumulation), matrix products only, so no host synchronization or library call breaks a CUDA graph.
- **One scale per row**: each score is one block-scaled NVFP4 product over all 128 channels (two k64 parts); the row scale is a constant
  unit, which removes the per-row dequantization from the inner loop. This fallback keeps values in FP8. The dense FP4 kernel instead uses Sol-Exp and FP4 probability/value products.

### Wide heads (256 channels)

Adaptive and Fast use a dedicated kernel for 256-channel heads: each head's channel ranges are measured while it is packed, and a row of
128 bytes holds 96 INT8 channels, 48 scaled E2M1 channels and their microscales when the compact form fits; the head keeps all 256
score channels wherever it would not.

## License and attribution

The [Sage3 GP notice](sagegp/sm120/sage3/NOTICE.md) covers the NVIDIA Sana contributions and WanGP additions to dense FP4 attention. The latter use the [WanGP Community License 2.0](sagegp/sm120/sage3/LICENSE.txt). The rest of SageGP is licensed under the Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). It is based on SageAttention by the
SageAttention team; please cite their papers ([README_SageAttention.md](README_SageAttention.md)) when you use it in research.

The optimizations SageGP adds on top of SageAttention (the RTX 50xx kernels and their build scripts in `csrc/sm120`, the packing,
selection and error-feedback kernels in `sagegp`, and the techniques described above) were developed by DeepBeepMeep for WanGP. If you
reuse them, in code or as a method, please credit **SageGP by DeepBeepMeep** with a link to this repository
(https://github.com/deepbeepmeep/SageGP) in your documentation, release notes or paper. Redistributions of the code must keep the
[NOTICE](NOTICE) file, as the Apache License requires.

```
@misc{sagegp,
  author       = {DeepBeepMeep},
  title        = {SageGP: faster precise, adaptive and FP4 attention kernels for GeForce Blackwell},
  year         = {2026},
  howpublished = {\url{https://github.com/deepbeepmeep/SageGP}}
}
```
