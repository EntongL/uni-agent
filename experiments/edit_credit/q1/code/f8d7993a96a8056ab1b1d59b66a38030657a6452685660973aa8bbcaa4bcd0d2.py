import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(
    X, OUT,
    R, C, D,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, BLOCK_D)

    # Load x tile: (BLOCK_R, BLOCK_C, BLOCK_D)
    x_ptrs = X + (offs_r[:, None, None] * C + offs_c[None, :, None]) * D + offs_d[None, None, :]
    mask = (offs_r[:, None, None] < R) & (offs_c[None, :, None] < C)
    x = tl.load(x_ptrs, mask=mask, other=1.0)

    # Product along D
    p = tl.prod(x, 2)  # (BLOCK_R, BLOCK_C)

    # tril: keep where row >= col
    tril = (offs_r[:, None] >= offs_c[None, :])
    p = tl.where(tril, p, 0.0)

    out_ptrs = OUT + offs_r[:, None] * C + offs_c[None, :]
    tl.store(out_ptrs, p, mask=(offs_r[:, None] < R) & (offs_c[None, :] < C))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        R, C, D = x.shape
        out = torch.empty((R, C), dtype=x.dtype, device=x.device)

        BLOCK_R = 16
        BLOCK_C = 16
        BLOCK_D = triton.next_power_of_2(D)

        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _prod_tril_kernel[grid](x, out, R, C, D, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D)
        return out
