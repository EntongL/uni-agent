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
    total,  # N * Ctot * S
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
    start = tl.program_id(0) * BLK
    for base in range(start, total, tl.num_programs(0) * BLK):
        offs = base + tl.arange(0, BLK)
        mask = offs < total
        n = offs // (Ctot * S)
        r = offs % (Ctot * S)
        c = r // S
        s = r % S

        out_off = n * Ctot * C_out + c * C_out + s

        xc = (c < C)
        t1c = (c >= C) & (c < C + T)
        t2c = (c >= C + T)

        xval = tl.load(x_ptr + n * C * C_in + c * C_in + s, mask=mask & xc, other=0.0)
        t1val = tl.load(t1_ptr + (c - C), mask=mask & t1c, other=0.0)
        t2val = tl.load(t2_ptr + (c - C - T), mask=mask & t2c, other=0.0)

        val = tl.where(xc, xval / divisor, tl.where(t1c, t1val, t2val))
        tl.store(out_ptr + out_off, val, mask=mask)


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

        total = N * Ctot * S
        BLK = 1024
        grid = (256,)
        _div_cat_kernel[grid](
            x, t1, t2, out,
            self.divisor,
            total, N, C, T, T2, S, Ctot, C_in, C_out,
            BLK=BLK,
        )
        return out
