import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr,          # [B, C_in, W]
    w_ptr,          # [C_out, C_in, K]
    cbias_ptr,      # [C_out]
    ebias_ptr,      # [C_out, 1]
    out_ptr,        # [B, C_out, Wout]
    B, C_in, C_out, K, W, Wout,
    NB,             # number of output rows = B * C_out
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    offs_p = tl.arange(0, BLOCK_P)
    p_mask = offs_p < Wout

    for r in range(pid, NB, nprog):
        # r indexes a contiguous output row: out[b, co, :] == out_ptr[r * Wout : r*Wout + Wout]
        b = r // C_out
        co = r - b * C_out
        row_base = r * Wout

        # Convolution: acc[p] = sum_{ci} sum_{k} w[co, ci, k] * x[b, ci, p + k]
        acc = tl.zeros((BLOCK_P,), dtype=x_ptr.dtype.element_ty)
        for ci in range(C_in):
            in_base = b * (C_in * W) + ci * W
            for k in range(K):
                w = tl.load(w_ptr + co * (C_in * K) + ci * K + k)
                xk = tl.load(x_ptr + in_base + (offs_p + k), mask=p_mask, other=0.0)
                acc += w * xk

        sp = tl.log(1.0 + tl.exp(acc))
        cbias = tl.load(cbias_ptr + co)
        ebias = tl.load(ebias_ptr + co)
        tl.store(out_ptr + row_base + offs_p, sp + cbias + ebias, mask=p_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv_bias = nn.Parameter(torch.randn(out_channels))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        Wout = W - K + 1
        out = torch.empty((B, C_out, Wout), device=x.device, dtype=x.dtype)

        BLOCK_P = triton.next_power_of_2(Wout)
        NB = B * C_out

        grid = (256,)
        _softplus_conv1d_kernel[grid](
            x, self.conv_weight, self.conv_bias, self.bias, out,
            B, C_in, C_out, K, W, Wout,
            NB,
            BLOCK_P=BLOCK_P,
        )
        return out
