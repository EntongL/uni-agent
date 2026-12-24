import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, K, L, LO, N,
    T_L: tl.constexpr,
    T_C: tl.constexpr,
    TK: tl.constexpr,
):
    pid_bn = tl.program_id(0)
    n = pid_bn % N
    b = pid_bn // N

    offs_c = tl.arange(0, T_C)
    c_mask = offs_c < C
    offs_t = tl.arange(0, T_L)

    xbase = x_ptr + b * (C * L)
    obase = out_ptr + (b * N + n) * LO

    for l0 in range(0, LO, T_L):
        offs_l = l0 + offs_t
        l_mask = offs_l < LO

        acc = tl.zeros((T_L,), dtype=x_ptr.dtype.element_ty)
        for k in range(0, K):
            wv = tl.load(w_ptr + n * (C * K) + offs_c * K + k, mask=c_mask, other=0.0)
            xs = offs_l + k
            xm = l_mask[:, None] & c_mask[None, :]
            xt = tl.load(xbase + offs_c[None, :] * L + xs[:, None], mask=xm, other=0.0)
            acc += tl.sum(xt * wv[None, :], axis=1)

        bv = tl.load(b_ptr + n)
        acc += bv
        acc = tl.maximum(acc, 0.0)
        tl.store(obase + offs_l, acc, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))
        self.C = in_channels
        self.K = kernel_size
        self.N = out_channels

    def forward(self, x):
        B, C, L = x.shape
        N = self.N
        K = self.K
        LO = L - K + 1

        out = torch.empty((B, N, LO), device=x.device, dtype=x.dtype)

        T_L = 16
        T_C = 64
        TK = triton.next_power_of_2(K)

        grid = (B * N,)
        _conv1d_relu_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            C, K, L, LO, N,
            T_L=T_L, T_C=T_C, TK=TK,
        )
        return out
