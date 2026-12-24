import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(Xp, Wp, Bp, Op,
                        L, C_in, C_out, K,
                        BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    # pid encodes (b, oc)
    oc = pid % C_out
    b = pid // C_out

    # pointer base for this (b, oc)
    # X layout: (B, C_in, L)  -> X[b, ic, t]
    # W layout: (C_out, C_in, K) -> W[oc, ic, k]
    # B layout: (C_out,)
    # O layout: (B, C_out, L) -> O[b, oc, t]

    bias = tl.load(Bp + oc)

    l0 = 0
    while l0 < L:
        t_off = l0 + tl.arange(0, BLOCK_T)
        t_mask = t_off < L
        acc = tl.full((BLOCK_T,), 0.0, tl.float32) + bias
        for ic in tl.static_range(C_in):
            # X[b, ic, t_off + k] for k in 0..K-1
            x_base = Xp + ((b * C_in + ic) * L)
            w_base = Wp + (oc * C_in + ic) * K
            for k in tl.static_range(K):
                xv = tl.load(x_base + (t_off + k), mask=t_mask & (t_off + k < L), other=0.0)
                wv = tl.load(w_base + k)
                acc += xv * wv
        # relu
        acc = tl.maximum(acc, 0.0)
        o_ptr = Op + ((b * C_out + oc) * L) + t_off
        tl.store(o_ptr, acc, mask=t_mask)
        l0 += BLOCK_T


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        out = torch.empty((B, C_out, L), device=x.device, dtype=x.dtype)

        BLOCK_T = 128
        num_bco = B * C_out
        grid = (num_bco,)

        x = x.contiguous()
        self.conv1d_weights = self.conv1d_weights.contiguous()
        self.conv1d_bias = self.conv1d_bias.contiguous()

        _conv1d_relu_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            L, C_in, C_out, K,
            BLOCK_T=BLOCK_T,
        )
        return out
