import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(Xp, Op, Cp,
                     B, H, W,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)
    b = offs // (H * W)
    hw = offs % (H * W)

    xbase = Xp + b * (3 * H * W) + hw
    v0 = tl.load(xbase, mask=mask, other=0.0)
    v1 = tl.load(xbase + H * W, mask=mask, other=0.0)
    v2 = tl.load(xbase + 2 * H * W, mask=mask, other=0.0)

    p = v0 * v1 * v2
    pbits = p.to(tl.float32).bitcast(tl.int64)
    obits = tl.load(Op + hw, mask=mask, other=0)
    rbits = pbits ^ obits
    r = rbits.to(tl.int32).bitcast(tl.float32)
    tl.store(Cp + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, K, H, W = x.shape
        assert K == 3
        x = x.contiguous()
        other = self.other.contiguous().view(H * W)
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        total = B * H * W
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _prod_xor_kernel[grid](x, other, out, B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
