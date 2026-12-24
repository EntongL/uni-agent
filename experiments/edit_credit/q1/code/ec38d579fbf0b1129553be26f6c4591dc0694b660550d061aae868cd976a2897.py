import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_channels, out_channels, sequence_length, kernel_size,
    L_OUT,
    BLOCK_L: tl.constexpr,
):
    # x: [in_channels, sequence_length]
    # w: [out_channels, in_channels, kernel_size]
    # b: [out_channels]
    # out: [L_OUT, out_channels]  (transposed for mm)
    # out[l, oc] = sum_{ic, k} w[oc, ic, k] * x[ic, l + k] + b[oc]
    l0 = tl.program_id(0) * BLOCK_L
    l_off = l0 + tl.arange(0, BLOCK_L)
    l_mask = l_off < L_OUT

    for oc in range(out_channels):
        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
        for ic in range(in_channels):
            for k in range(kernel_size):
                x_vals = tl.load(x_ptr + ic * sequence_length + (l_off + k),
                                 mask=l_mask, other=0.0)
                w_val = tl.load(w_ptr + (oc * in_channels + ic) * kernel_size + k)
                acc += w_val * x_vals
        b_val = tl.load(b_ptr + oc)
        acc += b_val
        tl.store(out_ptr + l_off * out_channels + oc, acc, mask=l_mask)


@triton.jit
def _mm_bias_kernel(
    a_ptr, w_ptr, b_ptr, out_ptr,
    L, out_channels, hidden_size,
    BLOCK_L: tl.constexpr,
):
    # a: [L, out_channels]
    # w: [out_channels, hidden_size]
    # b: [hidden_size]
    # out: [L, hidden_size]
    # out[l, h] = sum_c a[l, c] * w[c, h] + b[h]
    l0 = tl.program_id(0) * BLOCK_L
    l_off = l0 + tl.arange(0, BLOCK_L)
    l_mask = l_off < L

    for h in range(hidden_size):
        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
        for c in range(out_channels):
            a_vals = tl.load(a_ptr + l_off * out_channels + c, mask=l_mask, other=0.0)
            w_val = tl.load(w_ptr + c * hidden_size + h)
            acc += a_vals * w_val
        b_val = tl.load(b_ptr + h)
        acc += b_val
        tl.store(out_ptr + l_off * hidden_size + h, acc, mask=l_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, hidden_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.hidden_size = hidden_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.weight = nn.Parameter(torch.randn(out_channels, hidden_size))
        self.bias = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x, y):
        x0 = x[0].contiguous()  # [in_channels, sequence_length]
        sequence_length = x0.shape[1]
        L_OUT = sequence_length - self.kernel_size + 1
        out_channels = self.out_channels
        hidden_size = self.hidden_size

        # conv output stored transposed: [L_OUT, out_channels]
        conv_out = torch.empty((L_OUT, out_channels), device=x.device, dtype=torch.float32)
        BLOCK_L = 32
        grid1 = (triton.cdiv(L_OUT, BLOCK_L),)
        _conv1d_kernel[grid1](
            x0, self.conv1d.weight, self.conv1d.bias, conv_out,
            self.in_channels, out_channels, sequence_length, self.kernel_size,
            L_OUT,
            BLOCK_L=BLOCK_L,
        )

        result = torch.empty((L_OUT, hidden_size), device=x.device, dtype=torch.float32)
        grid2 = (triton.cdiv(L_OUT, BLOCK_L),)
        _mm_bias_kernel[grid2](
            conv_out, self.weight, self.bias, result,
            L_OUT, out_channels, hidden_size,
            BLOCK_L=BLOCK_L,
        )
        return result
