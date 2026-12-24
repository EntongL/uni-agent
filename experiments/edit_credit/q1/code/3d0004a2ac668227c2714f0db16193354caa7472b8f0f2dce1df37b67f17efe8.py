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
    # NOTE: NPU fp64 only usable on scalars (no fp64 reductions / isnan), so the
    # argmax reduction runs on the input's native fp32 (bit-exact vs torch, which
    # reduces float32 directly). The fp64 rsqrt is done on the scalar index only.
    row = tl.program_id(0)
    base = x_ptr + row * N

    best_val = tl.full((), float("-inf"), tl.float32)
    best_idx = tl.full((), 0, tl.int32)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=float("-inf"))  # fp32
        gt = vals > best_val
        # first (smallest) offset in this block that beats the running best
        cand_idx = tl.min(tl.where(gt, offs, tl.full((), N, tl.int32)), 0)
        # its value; == best_val when nothing beats it (tie keeps earlier index)
        cand_val = tl.sum(tl.where(gt, vals, tl.full((), 0.0, tl.float32)), 0)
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
