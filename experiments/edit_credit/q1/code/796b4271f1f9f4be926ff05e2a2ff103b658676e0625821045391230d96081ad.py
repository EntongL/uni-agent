import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Y, M, L,
                           BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    out_c = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row_mask = offs_m < M

    base = offs_m * L + 2 * out_c
    x0 = tl.load(X + base, mask=row_mask, other=0.0)
    x1 = tl.load(X + base + 1, mask=row_mask, other=0.0)

    # mish(x) = x * tanh(softplus(x)); softplus(x) = log(1 + exp(x))
    m0 = x0 * tl.math.tanh(tl.log(1.0 + tl.exp(x0)))
    m1 = x1 * tl.math.tanh(tl.log(1.0 + tl.exp(x1)))
    avg = (m0 + m1) * 0.5

    tl.store(Y + offs_m * (L // 2) + out_c, avg, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, L = x.shape
        out = torch.empty((M, L // 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M, BLOCK_SIZE), L // 2)
        _mish_avgpool1d_kernel[grid](x, out, M, L, BLOCK_SIZE=BLOCK_SIZE)
        return out
