import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool_kernel(X, Out, L, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)

    offs = pid_o * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (L // 2)

    base = pid_b * L
    # avg_pool1d kernel_size=2 stride=2: output[j] = (x[2j] + x[2j+1]) / 2
    i0 = base + offs * 2
    i1 = i0 + 1

    x0 = tl.load(X + i0, mask=mask, other=0.0)
    x1 = tl.load(X + i1, mask=mask, other=0.0)

    m0 = x0 * tl.sigmoid(x0)
    m1 = x1 * tl.sigmoid(x1)

    res = (m0 + m1) * 0.5
    tl.store(Out + pid_b * (L // 2) + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, L = x.shape
        OL = L // 2
        out = torch.empty((B, OL), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 128
        grid = (B, triton.cdiv(OL, BLOCK_SIZE))
        _mish_avgpool_kernel[grid](x, out, L, BLOCK_SIZE=BLOCK_SIZE)
        return out
