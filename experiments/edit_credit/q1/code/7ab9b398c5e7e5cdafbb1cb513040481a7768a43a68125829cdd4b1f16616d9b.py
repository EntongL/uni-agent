import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_norm_stack_kernel(x_ptr, y_ptr, out_ptr,
                                M, N,
                                BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    xv = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    yv = tl.load(y_ptr + offs_n, mask=mask_n, other=0.0)

    xv_b = xv[:, None]
    yv_b = yv[None, :]

    res = tl.sqrt(xv_b * xv_b + yv_b * yv_b)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=mask)


def _npow2_cap(v, cap):
    # next power of two of v, capped at cap, without min()/max() builtins
    if v <= 0:
        v = 1
    p = 1
    while p < v:
        p = p << 1
    if p > cap:
        p = cap
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = int(x.numel())
        N = int(y.numel())
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = _npow2_cap(M, 1024)
        BN = _npow2_cap(N, 1024)

        grid_m = (M + BM - 1) // BM
        grid_n = (N + BN - 1) // BN
        grid = (grid_m, grid_n)
        _meshgrid_norm_stack_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
