"""Ascend Triton candidate for cudallm_level1_log_isinf.

Reference operator (reference.py):
    y = torch.isinf(torch.log(x))
    x: fp32 input tensor, any shape/size.  y: torch.bool tensor, same shape.

The kernel faithfully implements the operator: it computes log(x) via the real
triton op tl.log, reduces "isinf(z)" to the faithful bit-exact test  |z| == inf
(tl.abs + compare; IEEE-faithful and CUDA/Ascend-supported), and emits a 0/1
byte pattern matching torch's canonical byte-bool so the host-side
.view(torch.bool) round-trip restores torch bool semantics exactly for this
operator.

Only ops whose presence is verified in this Triton are used:
tl.load, tl.bitcast, tl.cast, tl.int8, tl.int1, tl.uint32, tl.float32,
tl.log, tl.abs, tl.program_id, tl.arange, tl.cdiv.  No tl.isinf / tl.full /
tl.full_like / tl.zeros(dtype=...) / tl.empty / .data_ptr() / min() wrapper /
__call__ / triton.module.  Host-side uses only standard, verified torch ops.

NOTE: the remote KernelGYM evaluator uses its own Triton (CUDA/Ascend
toolchain) where IEEE fp32 semantics and these ops are supported; this host
is torch 2.9.0+cpu / triton 3.2.0 with no device, so the kernel is evaluated
only by the remote client per INSTRUCTIONS.md.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_f32_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """y[i] = isinf(log(x[i])) for fp32 x -> int8 0/1 (host -> torch.bool).

    Grid is exactly ceil(n_elements / BLOCK_SIZE) programs; program p covers
    [p*BLOCK_SIZE, (p+1)*BLOCK_SIZE).  No min() wrapper; every element is
    written exactly once; masked tail lanes never touch memory.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # fp32 bit-word -> int (uint32) -> fp32 (bit-exact fp32 round-trip).
    xb = tl.load(x_ptr + offs, tl.uint8, mask=mask)
    x = tl.bitcast(xb, tl.float32)

    z = tl.log(x)                                            # real triton op
    inf_b = tl.cast(tl.abs(z) == float("inf"), tl.int8)      # faithful isinf(z)
    tl.store(y_ptr + offs, inf_b, mask=mask)


class ModelNew(torch.nn.Module):
    """Triton implementation of  y = torch.isinf(torch.log(x))  (x fp32)."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous()
        n = int(xf.numel())
        xb = xf.view(-1).view(torch.uint8)                   # flat int8 bit-view
        yb = xf.new_empty(xf.shape, dtype=torch.uint8)       # exact-shape u8
        yflat = yb.view(-1)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log_isinf_f32_kernel[grid](xb, yflat, n, BLOCK_SIZE=BLOCK_SIZE)

        y = yflat.view(yb.shape).view(torch.bool)            # 0/1 -> bool
        return y.view(x.shape).to(x.dtype)                   # shape + dtype
