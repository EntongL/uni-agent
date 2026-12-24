import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(X, T1, T2, Out,
                    B, Cin, C1, C2, C, H, W,
                    divisor,
                    total,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    step = num * BLOCK_SIZE

    for start in tl.range(base, total, step):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < total

        w = offs % W
        hw = offs // W
        h = hw % H
        bh = hw // H
        c_in = bh % Cin
        b = bh // Cin

        c_out = c_in + C1 + C2
        out_off = (((b * C + c_out) * H + h) * W + w)

        # base x / divisor
        val = tl.load(X + offs, mask=mask) / divisor

        # t1 occupies [Cin, Cin + C1)
        m1 = (c_out >= Cin) & (c_out < (Cin + C1)) & mask
        t1_c = c_out - Cin
        t1_off = t1_c * H * W + h * W + w
        val1 = tl.load(T1 + t1_off, mask=m1)

        # t2 occupies [Cin + C1, Cin + C1 + C2)
        m2 = (c_out >= (Cin + C1)) & (c_out < (Cin + C1 + C2)) & mask
        t2_c = c_out - (Cin + C1)
        t2_off = t2_c * H * W + h * W + w
        val2 = tl.load(T2 + t2_off, mask=m2)

        val = tl.where(m1, val1, val)
        val = tl.where(m2, val2, val)

        tl.store(Out + out_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, Cin, H, W = x.shape
        C = self.channels
        C1 = self.tensor1.shape[0]
        C2 = self.tensor2.shape[0]
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        total = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, Cin, C1, C2, C, H, W,
            float(self.divisor),
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
