import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics:
#   out = rsqrt( argmax(x, dim=self.dim, keepdim=self.keepdim) + 1e-10 )
# argmax returns an int64 index tensor; +1e-10 promotes it to float32.
# Whole op is done in Triton (no torch.argmax / torch.rsqrt).
@triton.jit
def _argmax_rsqrt_kernel(
    Xp, Op,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = Xp + row * N
    out_base = Op + row * N

    block_max = tl.full((BLOCK_SIZE,), float("-inf"), tl.float32)
    block_arg = tl.zeros((BLOCK_SIZE,), tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=float("-inf"))
        # first-occurrence argmax: on ties prefer smaller column.
        is_first = (vals > block_max) | ((vals == block_max) & (offs < block_arg))
        block_max = tl.where(is_first, vals, block_max)
        block_arg = tl.where(is_first, offs.to(tl.int32), block_arg)

    idx = tl.max(block_arg)  # int32 scalar
    out_val = (idx.to(tl.float32) + 1e-10)
    out_val = tl.rsqrt(out_val)

    # keepdim: one value per row, broadcast across all columns (matches argmax keepdim=True shape).
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    tl.store(out_base + offs, tl.full((BLOCK_SIZE,), out_val, tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        dev = x.device
        out = torch.empty((M, N), device=dev, dtype=torch.float32)
        BLOCK_SIZE = 128
        _argmax_rsqrt_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
