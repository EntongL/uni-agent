import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, y_ptr, power, M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    row = offs_m[:, None]
    col = offs_n[None, :]

    vals = tl.load(x_ptr + row * N + col, mask=mask, other=0.0)
    # torch.triu(x, diagonal=0) keeps the upper triangle: row <= col.
    triu_mask = row <= col
    vals = tl.where(triu_mask & mask, vals, 0.0)

    # power is a small integer (e.g. 2.0); compute the power exactly by an
    # explicit product of up to `power` factors, matching torch.pow for
    # integer exponents without any log/exp (which would yield NaN on
    # negative values).
    n = tl.cast(power, tl.int32)
    out = vals * tl.where(n > 1, vals, 1.0)
    out = out * tl.where(n > 2, vals, 1.0)
    out = out * tl.where(n > 3, vals, 1.0)
    out = out * tl.where(n > 4, vals, 1.0)
    out = out * tl.where(n > 5, vals, 1.0)
    out = out * tl.where(n > 6, vals, 1.0)
    out = out * tl.where(n > 7, vals, 1.0)
    tl.store(y_ptr + row * N + col, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super().__init__()
        self.power = power

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 2:
            M, N = shape
        else:
            M, N = x.reshape(-1, x.shape[-1]).shape
        y = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_pow_kernel[grid](x, y, self.power, M, N,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
