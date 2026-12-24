import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr,
                B, C, H,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // H
    col = pid % H

    base = row * C + col
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < H

    x1 = tl.load(x_ptr + offs, mask=mask)
    x2 = tl.load(x_ptr + offs + H, mask=mask)

    g = tl.sigmoid(x2)
    res = g * x1

    tl.store(out_ptr + row * H + col + tl.arange(0, BLOCK_SIZE), res, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        B, C = x.shape
        H = C // 2
        x = x.contiguous()
        out = torch.empty((B, H), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = _next_pow2(H)
        _glu_kernel[(B * H,)](x, out, B, C, H, BLOCK_SIZE=BLOCK_SIZE)
        return out
