import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def argmin_mid_kernel(x_ptr, out_ptr, stride_b, stride_m, stride_n,
                      M, N, total, BLOCK: tl.constexpr):
    # Each program handles a strided subset of the (B, N) output elements and
    # reduces each over the middle dim m in [0, M).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for flat in range(pid, total, nprog):
        n = flat % N
        b = flat // N
        base = b * stride_b + n * stride_n

        best_val = tl.full((), float("inf"), tl.float32)
        best_idx = 0

        for start in range(0, M, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < M
            vals = tl.load(x_ptr + base + offs * stride_m, mask=mask,
                           other=float("inf"))
            # Strict less-than keeps the first occurrence on ties (argmin).
            is_better = vals < best_val
            idx = tl.where(is_better, vals, float("inf"))
            new_val = tl.min(idx, axis=0)
            if new_val < best_val:
                best_val = new_val
                best_idx = start + tl.argmin(idx, axis=0)

        tl.store(out_ptr + flat, best_idx)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, M, N = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty(B, N, dtype=torch.int64, device=x.device)
        BLOCK = 1024
        grid = (256,)
        argmin_mid_kernel[grid](x, out, x.stride(0), x.stride(1), x.stride(2),
                                M, N, B * N, BLOCK=BLOCK)
        return out
