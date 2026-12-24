import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    C, H, W,
    KH, KW,
    Hout, Wout,
    R,          # Hout * Wout
    NTILE,      # cdiv(R, BLOCK)
    BLOCK: tl.constexpr,
    LRELU_SLOPE,
):
    # 2D program: (bc, tile). Inner element loop is scalar (tl.range) so the
    # kernel launches with a small coreDim (2 * NTILE << 65535) and avoids the
    # vectorized tl.arange path that trips the Ascend vector/coreDim limit.
    bc = tl.program_id(0)
    t = tl.program_id(1)
    b = bc // C
    c = bc % C

    x_base = x_ptr + bc * H * W
    o_base = out_ptr + bc * R

    for i in tl.range(t * BLOCK, (t + 1) * BLOCK):
        oh = i // Wout
        ow = i % Wout
        base = tl.full((), float('-inf'), tl.float32)
        for kh in tl.range(KH):
            for kw in tl.range(KW):
                base = tl.maximum(base, tl.load(x_base + (oh + kh) * W + (ow + kw)))
        lrelu = tl.where(base > 0.0, base, base * LRELU_SLOPE)
        elu = tl.where(lrelu > 0.0, lrelu, tl.exp(lrelu) - 1.0)
        tl.store(o_base + i, elu)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh = kernel_size[0]
        self.kw = kernel_size[1]
        self.lrelu_slope = 0.01  # nn.LeakyReLU default negative_slope
        self.block = 1024

    def forward(self, x):
        B, C, H, W = x.shape
        Hout = H - self.kh + 1
        Wout = W - self.kw + 1
        R = Hout * Wout
        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BC = B * C
        NTILE = (R + self.block - 1) // self.block
        _maxpool_leakyrelu_elu_kernel[(BC, NTILE)](
            x, out, C, H, W, self.kh, self.kw, Hout, Wout, R, NTILE,
            self.block, self.lrelu_slope)
        # The kernel stores results into `out`; return that tensor (same shape
        # as the reference output) rather than the launcher's CompiledKernel.
        return out
