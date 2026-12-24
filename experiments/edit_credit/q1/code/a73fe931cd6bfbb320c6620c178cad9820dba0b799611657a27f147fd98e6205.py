import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _xor32(a, b):
    return tl.inline_asm_elementwise(
        "xor.b32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _bn2d_xor_kernel(
    X, OTH, OUT, W, B, RM, RSTD,
    HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // tl.cdiv(HW, BLOCK_SIZE)
    blk = pid % tl.cdiv(HW, BLOCK_SIZE)

    mean = tl.load(RM + n)
    rstd = tl.load(RSTD + n)
    w = tl.load(W + n)
    b = tl.load(B + n)

    offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    idx = n * HW + offs

    x = tl.load(X + idx, mask=mask)
    normed = (x - mean) * rstd
    y = normed * w + b

    yi = y.to(tl.int32)
    oi = tl.load(OTH + idx, mask=mask).to(tl.int32)
    res = _xor32(yi, oi).to(tl.float32)

    tl.store(OUT + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        eps = self.bn.eps
        x2 = x.float().contiguous()
        other = self.other.float().contiguous()
        out = torch.empty_like(x2)

        mean = self.bn.running_mean
        rstd = torch.rsqrt(self.bn.running_var + eps)

        HW = H * W
        BLOCK_SIZE = 128
        hw_blocks = triton.cdiv(HW, BLOCK_SIZE)
        grid = (N * C * hw_blocks,)
        _bn2d_xor_kernel[grid](
            x2, other, out, self.bn.weight, self.bn.bias, mean, rstd,
            HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
