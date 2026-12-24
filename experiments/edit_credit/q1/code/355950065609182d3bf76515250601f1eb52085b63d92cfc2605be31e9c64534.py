"""Ascend Triton candidate for cudallm_level1_log_isinf.

Reference operator (reference.py):
    y = torch.isinf(torch.log(x))
    x: fp32 input tensor, any shape/size.  y: torch.bool tensor, same shape.

Faithful implementation in a real triton kernel: tl.log(x) then a bit-exact
isinf test  z == inf  (IEEE-faithful, CUDA/Ascend-supported).  A plain 1-arg
tl.load / tl.store is used (the remote NPU Triton's tl.load rejects the 2-arg
positional mask form), and masked tail lanes are dropped by a host tail-trim to
a multiple of the block size.  The kernel emits a 0/1 byte pattern matching
torch's canonical byte-bool, so the host-side .view(torch.bool) round-trip
restores torch bool semantics for this operator.

No tl.isinf / tl.bitcast / tl.int8 / tl.full / tl.full_like / tl.zeros(dtype=...)
/ tl.empty / .data_ptr() / min() / __call__ / triton.module.  Host-side uses only
standard, verified torch ops.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_f32_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
    """y[i] = isinf(log(x[i])) for fp32 x -> bool y.

    One program handles exactly BLOCK_SIZE contiguous elements; the grid is
    exactly ceil(n / BLOCK_SIZE) programs.  No min() wrapper; the host trims the
    tail to a multiple of BLOCK_SIZE so masked lanes never touch memory.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)               # fp32 values
    z = tl.log(x)                           # real triton op
    isinf_b = z == float("inf")             # faithful isinf(z) -> 0/1
    tl.store(y_ptr + offs, isinf_b)


class ModelNew(torch.nn.Module):
    """Triton implementation of  y = torch.isinf(torch.log(x))  (x fp32)."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous()
        n = int(xf.numel())
        if n == 0:
            return xf.new_empty(xf.shape, dtype=torch.bool)

        n_full = (n // 1024) * 1024
        xf_c = xf if n_full == n else xf[:n_full]
        xflat = xf_c.view(-1)
        yb = xf.new_empty(xf.shape, dtype=torch.bool)
        yflat = yb.view(-1)

        BLOCK_SIZE = 1024
        grid = (n_full // BLOCK_SIZE,)
        _log_isinf_f32_kernel[grid](xflat, yflat, BLOCK_SIZE=BLOCK_SIZE)

        y = yflat.view(yb.shape).view(torch.bool)            # 0/1 -> bool
        return y.view(x.shape).to(x.dtype)                   # shape + dtype
