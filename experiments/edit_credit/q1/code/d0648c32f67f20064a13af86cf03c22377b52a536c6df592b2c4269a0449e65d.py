import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_triu_kernel(
    x_ptr, power_ptr, triu_ptr, out_ptr,
    M, N,
    diagonal,
    EXPONENT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    # integer exponentiation via compile-time loop (handles negative bases)
    result = tl.full([BLOCK_M, BLOCK_N], 1.0, dtype=x.dtype)
    for _ in tl.static_range(EXPONENT):
        result = result * x
    x = result
    # triu: keep where col - row >= diagonal
    triu_mask1 = (offs_n[None, :] - offs_m[:, None]) >= diagonal
    x = tl.where(triu_mask1 & mask, x, 0.0)
    # add power_tensor
    p = tl.load(power_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    x = x + p
    # second triu
    x = tl.where(triu_mask1 & mask, x, 0.0)
    # add triu_tensor
    t = tl.load(triu_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    x = x + t
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_exponent, upper_triangle_indices, power_shape, triu_shape):
        super().__init__()
        self.power_exponent = power_exponent
        self.upper_triangle_indices = upper_triangle_indices
        self.power_tensor = nn.Parameter(torch.randn(power_shape))
        self.triu_tensor = nn.Parameter(torch.randn(triu_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _pow_triu_kernel[grid](
            x, self.power_tensor, self.triu_tensor, out,
            M, N,
            self.upper_triangle_indices,
            EXPONENT=int(self.power_exponent),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
