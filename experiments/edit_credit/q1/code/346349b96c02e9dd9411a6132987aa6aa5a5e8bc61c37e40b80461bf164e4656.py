import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr,            # (N, C, W)  raw input
    w_ptr,            # (C, M, K)  in-channel, out-channel, kernel  (F.conv1d layout)
    cbias_ptr,        # (M,)       conv bias
    out_ptr,          # (N, M, W_out) conv output (padded)
    W, W_out,         # runtime scalars
    C: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,  # left padding (== right padding here)
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // M
    m = pid % M

    offs_w = tl.arange(0, BLOCK_W)
    mask = offs_w < W_out
    x_base = x_ptr + n * C * W

    # output[o] = sum_c sum_k w[c, m, k] * x[c, o + k - P]  (zero outside [0, W))
    acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    for c in tl.static_range(C):
        for k in tl.static_range(K):
            pos = offs_w + k - P
            xv = tl.load(x_base + c * W + pos, mask=mask & (pos >= 0) & (pos < W), other=0.0)
            wv = tl.load(w_ptr + c * M * K + m * K + k)
            acc += xv * wv

    cb = tl.load(cbias_ptr + m)
    acc = acc + cb
    tl.store(out_ptr + n * M * W_out + m * W_out + offs_w, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = kernel_size // 2
        self.dilation = 1
        self.groups = 1
        # Conv weight in the (C, M, K) layout that F.conv1d expects.
        self.conv_weight = nn.Parameter(
            torch.empty(in_channels, out_channels, kernel_size)
        )
        nn.init.kaiming_uniform_(self.conv_weight, a=5 ** 0.5)
        fan_in = in_channels * kernel_size
        bound = 1.0 / (fan_in ** 0.5)
        self.conv_bias = nn.Parameter(torch.empty(out_channels).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, W = x.shape
        M = self.out_channels
        K = self.kernel_size
        P = self.padding
        W_out = W + 2 * P - (K - 1) * self.dilation

        w = self.conv_weight          # (C, M, K)
        cb = self.conv_bias           # (M,)

        conv_out = torch.empty((N, M, W_out), device=x.device, dtype=x.dtype)
        if W_out <= 128:
            BLOCK_W = 128
        elif W_out <= 256:
            BLOCK_W = 256
        elif W_out <= 512:
            BLOCK_W = 512
        else:
            BLOCK_W = 1024
        grid = (N * M,)
        _conv1d_kernel[grid](
            x, w, cb, conv_out,
            W, W_out,
            C=C, M=M, K=K, P=P,
            BLOCK_W=BLOCK_W,
        )
        # Mirror the reference: maximum with the per-channel bias (M, 1) broadcasts.
        return torch.maximum(conv_out, self.bias)
