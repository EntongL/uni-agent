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

    # first-wins argmax scan across blocks.
    best_val = tl.full((), float("-inf"), tl.float64)
    best_idx = tl.full((), 0, tl.int32)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float64)
        # block-local argmax (first index on ties, like torch)
        cand_val = tl.max(vals, 0)
        cand_idx = tl.argmax(vals, 0)
        # strict '>' keeps the earliest block's index on cross-block ties
        best_idx = tl.where(cand_val > best_val, start + cand_idx, best_idx)
        best_val = tl.maximum(best_val, cand_val)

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
