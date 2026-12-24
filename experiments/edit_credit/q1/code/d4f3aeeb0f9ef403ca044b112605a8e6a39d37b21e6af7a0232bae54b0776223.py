import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    # argmax along dim=1 (axis of length N), then rsqrt(idx + 1e-10).
    row = tl.program_id(0)
    base = x_ptr + row * N

    # scalar accumulation (no intra-block reduction needed for a 1-D scan)
    best_val = float("-inf")
    best_idx = tl.zeros((), dtype=tl.int32)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=float("-inf"))
        vals64 = vals.to(tl.float64)
        cur_max = tl.max(vals64, 0)
        eq = vals64 == cur_max
        if tl.sum(eq, 0) > 0:
            best_idx = start + tl.min(tl.where(eq, offs, tl.full((), N, tl.int32)), 0)
            best_val = cur_max

    idx64 = best_idx.to(tl.float64)
    val = 1e-10 / tl.sqrt(idx64 + 1e-10)  # rsqrt == 1/sqrt
    tl.store(out_ptr + row, val)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), dtype=torch.float64, device=x.device)
        BLOCK_N = 256
        _argmax_rsqrt_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
