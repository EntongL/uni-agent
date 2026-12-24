import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_kernel(
    X, W, B, OUT,
    N, C_in, C_out, L, K,
    BLOCK_L: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_l = tl.program_id(2)

    l0 = pid_l * BLOCK_L
    offs_l = l0 + tl.arange(0, BLOCK_L)
    mask_l = offs_l < L

    # PyTorch valid conv1d: out[n,o,t] = bias[o] + sum_c sum_k w[o,c,k] * x[n,c, t + k - (K-1)]
    acc = tl.zeros((BLOCK_L,), dtype=X.dtype.element_ty)
    KM1 = K - 1
    for c in tl.range(0, C_in):
        for k in tl.range(0, K):
            src_l = offs_l + k - KM1
            mask = mask_l & (src_l >= 0) & (src_l < L)
            xptr = X + (pid_n * C_in + c) * L + src_l
            xv = tl.load(xptr, mask=mask, other=0.0)
            wval = tl.load(W + (pid_o * C_in + c) * K + k)
            acc += xv * wval

    bval = tl.load(B + pid_o)
    acc += bval

    # reference applies torch.ge(conv, 0.0) -> bool tensor (conv >= 0)
    cmp = acc >= 0.0
    outv = tl.where(cmp, 1, 0)

    optr = OUT + (pid_n * C_out + pid_o) * L + offs_l
    tl.store(optr, outv, mask=mask_l)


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

        BLOCK_L = 128
        grid = (N, C_out, triton.cdiv(L, BLOCK_L))
        _conv1d_ge_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            N, C_in, C_out, L, K,
            BLOCK_L=BLOCK_L,
        )
        return out
