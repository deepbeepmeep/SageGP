# Sage3 GP dense FP4 attention

The SM120 implementation of [Sol-Attn2 in NVIDIA Sana](https://github.com/NVlabs/Sana/tree/03bd0029455e1295cd9055352c7ea67bc2adfb9d)
supplies the unmodified `mma.cuh`, `fragments.cuh` and `packing.cuh` headers.
The other CUDA files adapt the upstream SM120 kernels for dense traversal, FP4
packing, calibrated Sol-Exp and conditioning correction. Upstream code is
licensed under Apache-2.0, reproduced in the SageGP distribution's LICENSE.
DeepBeepMeep's 2027 grouped kernel adds shared K/V heads, disjoint query
ranges, and a separate softmax mass for zero-valued attention sinks.

The error-feedback solver in `prepare.py` is adapted from SageGP (Apache-2.0).
WanGP's calibration and packing contributions are covered by the accompanying
`LICENSE.txt` (WanGP Community License 2.0). Changes by DeepBeepMeep, 2026.

PyTorch, CUDA and the host compiler are separate dependencies. The package
contains no model weights, activations or evaluation data.
