import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Out, N, S,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_SIZE
    offs_c = c0 + tl.arange(0, BLOCK_SIZE)
    mask = offs_c < (S // 2)
    x0 = tl.load(X + row * S + 2 * offs_c, mask=mask)
    x1 = tl.load(X + row * S + 2 * offs_c + 1, mask=mask)
    m0 = x0 * tl.sigmoid(x0)
    m1 = x1 * tl.sigmoid(x1)
    avg = (m0 + m1) * 0.5
    tl.store(Out + row * (S // 2) + offs_c, avg, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, S = x.shape
        out = torch.empty((N, S // 2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (N, triton.cdiv(S // 2, BLOCK_SIZE))
        _mish_avgpool1d_kernel[grid](x, out, N, S, BLOCK_SIZE=BLOCK_SIZE)
        return out
