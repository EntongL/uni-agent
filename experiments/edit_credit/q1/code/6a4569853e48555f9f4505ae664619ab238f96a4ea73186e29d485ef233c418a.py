import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    divisor,
    N,      # batch
    C,      # input channels (x.shape[1])
    T,      # tensor1 channels
    T2,     # tensor2 channels
    S,      # spatial size (H*W)
    Ctot,   # total output channels
    C_in,   # x stride in channel dim (H*W)
    C_out,  # out stride in channel dim (H*W)
    BLK: tl.constexpr,
):
    n = tl.program_id(0)
    xbase = x_ptr + n * C * C_in
    obase = out_ptr + n * Ctot * C_out

    for c in range(0, Ctot, tl.num_programs(1)):
        xc = (c < C)
        t1c = (c >= C) & (c < C + T)
        t2c = (c >= C + T)

        xrow = xbase + c * C_in
        orow = obase + c * C_out

        for s in range(0, S, BLK):
            offs = s + tl.arange(0, BLK)
            mask = offs < S
            xval = tl.load(xrow + offs, mask=mask & xc, other=0.0)
            t1val = tl.load(t1_ptr + (c - C), mask=mask & t1c, other=0.0)
            t2val = tl.load(t2_ptr + (c - C - T), mask=mask & t2c, other=0.0)
            val = tl.where(xc, xval / divisor, tl.where(t1c, t1val, t2val))
            tl.store(orow + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        N, C, H, W = x.shape
        S = H * W
        C_in = S
        C_out = S
        T = self.tensor1.shape[0]
        T2 = self.tensor2.shape[0]
        Ctot = C + T + T2
        out = torch.empty((N, Ctot, H, W), dtype=x.dtype, device=x.device)

        t1 = self.tensor1.reshape(T)
        t2 = self.tensor2.reshape(T2)

        BLK = 64
        grid = (N, Ctot)
        _div_cat_kernel[grid](
            x, t1, t2, out,
            self.divisor,
            N, C, T, T2, S, Ctot, C_in, C_out,
            BLK=BLK,
        )
        return out
