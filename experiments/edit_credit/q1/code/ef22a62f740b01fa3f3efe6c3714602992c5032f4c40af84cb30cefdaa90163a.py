import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_kernel(
    X, W, B, OUT,
    N, C_in, C_out, L, K,
    BL: tl.constexpr,
):
    # Persistent-CTA formulation for Ascend (coreDim must be <= 65535).
    # grid = (256, C_out): axis0 is a looping worker over the flattened (n, lchunk)
    # work list via tl.num_programs(0); axis1 is the output channel.
    pid = tl.program_id(0)          # looping worker id in [0, 256)
    pid_o = tl.program_id(1)        # output channel
    NUM_P = tl.num_programs(0)      # 256

    offs_t = tl.arange(0, BL)
    KM1 = K - 1
    bval = tl.load(B + pid_o)

    LCHUNKS = (L + BL - 1) // BL
    TOTAL = N * LCHUNKS
    for item in tl.range(pid, TOTAL, NUM_P):
        n = item // LCHUNKS
        lc = item % LCHUNKS
        tl_t = lc * BL + offs_t
        mask_t = tl_t < L

        acc = tl.zeros((BL,), dtype=X.dtype.element_ty)
        for c in tl.range(0, C_in):
            xb = X + (n * C_in + c) * L
            for k in tl.range(0, K):
                tl_x = tl_t + k - KM1
                msk = mask_t & (tl_x >= 0) & (tl_x < L)
                xv = tl.load(xb + tl_x, mask=msk, other=0.0)
                wv = tl.load(W + (pid_o * C_in + c) * K + k)
                acc += xv * wv

        acc += bval
        outv = tl.where(acc >= 0.0, 1, 0)
        ob = OUT + (n * C_out + pid_o) * L
        tl.store(ob + tl_t, outv, mask=mask_t)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size

        out = torch.empty((N, C_out, L), device=x.device, dtype=torch.bool)

        BL = 128
        grid = (256, C_out)
        _conv1d_ge_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            N, C_in, C_out, L, K,
            BL=BL,
        )
        return out
