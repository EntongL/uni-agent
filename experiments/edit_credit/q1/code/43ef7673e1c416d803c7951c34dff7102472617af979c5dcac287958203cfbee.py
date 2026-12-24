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


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM = min(triton.next_power_of_2(max(1, M)), 1024)
        BN = min(triton.next_power_of_2(max(1, N)), 1024)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _meshgrid_norm_stack_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
