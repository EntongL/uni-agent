import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def argmin_dim1_kernel(x_ptr, out_ptr, stride_m, stride_n,
                       N, BLOCK: tl.constexpr):
    # Each program reduces one output row (fixed m) over the full N dimension.
    m = tl.program_id(0)
    base = m * stride_m

    best_val = tl.full((), float("inf"), tl.float32)
    best_idx = 0

    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(x_ptr + base + offs * stride_n, mask=mask,
                       other=float("inf"))
        # Strict less-than keeps the first occurrence on ties (argmin semantics).
        is_better = vals < best_val
        idx = tl.where(is_better, vals, float("inf"))
        new_val = tl.min(idx, axis=0)
        if new_val < best_val:
            best_val = new_val
            best_idx = start + tl.argmin(idx, axis=0)

    tl.store(out_ptr + m, best_idx)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty(M, dtype=torch.int64, device=x.device)
        BLOCK = 1024
        argmin_dim1_kernel[(M,)](x, out, x.stride(0), x.stride(1), N,
                                 BLOCK=BLOCK)
        return out
