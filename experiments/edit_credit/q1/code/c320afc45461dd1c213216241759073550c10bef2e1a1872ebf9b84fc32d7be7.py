import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(Xp, Wp, Bp, Op,
                        L_in, L_out, C_in, C_out, K,
                        BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    oc = pid % C_out
    b = pid // C_out

    bias = tl.load(Bp + oc)

    l0 = 0
    while l0 < L_out:
        t_off = l0 + tl.arange(0, BLOCK_T)
        t_mask = t_off < L_out
        acc = tl.full((BLOCK_T,), 0.0, tl.float32) + bias
        for ic in tl.range(0, C_in):
            x_base = Xp + ((b * C_in + ic) * L_in)
            w_base = Wp + (oc * C_in + ic) * K
            for k in tl.range(0, K):
                xt = t_off + k
                xv = tl.load(x_base + xt, mask=t_mask & (xt < L_in), other=0.0)
                wv = tl.load(w_base + k)
                acc += xv * wv
        acc = tl.maximum(acc, 0.0)
        o_ptr = Op + ((b * C_out + oc) * L_out) + t_off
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
        B, C_in, L_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L_in - K + 1
        out = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_T = 128
        num_bco = B * C_out
        grid = (num_bco,)

        x = x.contiguous()
        w = self.conv1d_weights.contiguous()
        bs = self.conv1d_bias.contiguous()

        _conv1d_relu_kernel[grid](
            x, w, bs, out,
            L_in, L_out, C_in, C_out, K,
            BLOCK_T=BLOCK_T,
        )
        return out
