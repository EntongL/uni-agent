import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_norm_stack_kernel(x_ptr, y_ptr, out_ptr,
                                M, N,
                                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N
    mask = mask_m[:, None] & mask_n[None, :]
    xv = tl.load(x_ptr + rm, mask=mask_m, other=0.0)
    yv = tl.load(y_ptr + rn, mask=mask_n, other=0.0)
    xv_b = xv[:, None]
    yv_b = yv[None, :]
    acc = tl.sqrt(xv_b * xv_b + yv_b * yv_b)
    out_off = rm[:, None] * N + rn[None, :]
    tl.store(out_ptr + out_off, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()
        out = torch.empty((M, N), device=x.device, dtype=torch.promote_types(x.dtype, y.dtype))
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _meshgrid_norm_stack_kernel[grid](x, y, out, M, N,
                                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
