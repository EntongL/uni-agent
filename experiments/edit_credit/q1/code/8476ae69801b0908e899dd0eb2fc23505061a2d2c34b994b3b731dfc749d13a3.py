import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(X, T1, T2, Out,
                    B, Cin, C1, C2, C, H, W,
                    divisor,
                    nrows,
                    BLOCK_SIZE: tl.constexpr):
    # row = b * C * H + c_out * H + h  (contiguous in w)
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    step = num * BLOCK_SIZE

    HW = H * W
    for row in tl.range(base, nrows, step):
        b = row // (C * H)
        r = row % (C * H)
        c_out = r // H
        h = r % H

        c_in = c_out - C1 - C2
        is_x = c_in >= 0
        t1_c = c_out - Cin
        m1 = (c_out >= Cin) & (c_out < (Cin + C1))
        t2_c = c_out - (Cin + C1)
        m2 = (c_out >= (Cin + C1)) & (c_out < (Cin + C1 + C2))

        x_off = (b * Cin + c_in) * HW + h * W
        t1_off = t1_c * HW + h * W
        t2_off = t2_c * HW + h * W
        out_off = row * W

        w = tl.arange(0, BLOCK_SIZE)
        mask = w < W

        xv = tl.load(X + x_off + w, mask=mask) / divisor
        v1 = tl.load(T1 + t1_off + w, mask=mask & m1)
        v2 = tl.load(T2 + t2_off + w, mask=mask & m2)

        val = tl.where(is_x, xv, tl.where(m1, v1, v2))

        tl.store(Out + out_off + w, val, mask=mask)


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
        nrows = B * C * H
        BLOCK_SIZE = 1024
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, Cin, C1, C2, C, H, W,
            float(self.divisor),
            nrows,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
