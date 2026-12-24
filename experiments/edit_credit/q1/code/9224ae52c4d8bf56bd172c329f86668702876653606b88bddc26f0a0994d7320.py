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
    # out: [out_channels, L_OUT]
    # x: [in_channels, sequence_length]
    # w: [out_channels, in_channels, kernel_size]
    # b: [out_channels]
    oc = tl.program_id(0)
    l_off = tl.program_id(1) * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_off < L_OUT
    # conv1d: out[oc, l] = sum_{ic, k} w[oc, ic, k] * x[ic, l + k]
    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for ic in range(in_channels):
        for k in range(kernel_size):
            x_vals = tl.load(x_ptr + ic * sequence_length + (l_off + k),
                             mask=l_mask, other=0.0)
            w_val = tl.load(w_ptr + (oc * in_channels + ic) * kernel_size + k)
            acc += w_val * x_vals
    b_val = tl.load(b_ptr + oc)
    acc += b_val
    tl.store(out_ptr + oc * L_OUT + l_off, acc, mask=l_mask)


@triton.jit
def _mm_kernel(
    a_ptr, w_ptr, b_ptr, out_ptr,
    L, out_channels, hidden_size,
    BLOCK_L: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # a: [L, out_channels]  (conv output transposed)
    # w: [out_channels, hidden_size]
    # b: [hidden_size]
    # out: [L, hidden_size]
    l0 = tl.program_id(0) * BLOCK_L
    h0 = tl.program_id(1) * BLOCK_H
    l_off = l0 + tl.arange(0, BLOCK_L)
    h_off = h0 + tl.arange(0, BLOCK_H)
    l_mask = l_off < L
    h_mask = h_off < hidden_size
    acc = tl.zeros((BLOCK_L, BLOCK_H), dtype=tl.float32)
    for c in range(out_channels):
        a_vals = tl.load(a_ptr + l_off * out_channels + c, mask=l_mask, other=0.0)
        w_vals = tl.load(w_ptr + c * hidden_size + h_off, mask=h_mask, other=0.0)
        acc += a_vals[:, None] * w_vals[None, :]
    b_vals = tl.load(b_ptr + h_off, mask=h_mask, other=0.0)
    b_2d = tl.reshape(b_vals, (1, BLOCK_H))
    acc += b_2d
    tl.store(out_ptr + l_off * hidden_size + h_off, acc,
             mask=l_mask[:, None] & h_mask[None, :])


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
        x = x[0].contiguous()  # first batch: [in_channels, sequence_length]
        w = self.conv1d.weight  # [out_channels, in_channels, kernel_size]
        b = self.conv1d.bias    # [out_channels]
        sequence_length = x.shape[1]
        L_OUT = sequence_length - self.kernel_size + 1
        out_channels = self.out_channels
        hidden_size = self.hidden_size

        conv_out = torch.empty((out_channels, L_OUT), device=x.device, dtype=torch.float32)
        BLOCK_L = 32
        grid1 = (out_channels, triton.cdiv(L_OUT, BLOCK_L))
        _conv1d_kernel[grid1](
            x, w, b, conv_out,
            self.in_channels, out_channels, sequence_length, self.kernel_size,
            L_OUT,
            BLOCK_L=BLOCK_L,
        )

        # a = conv_out transposed: [L_OUT, out_channels]
        a = conv_out.t().contiguous()
        result = torch.empty((L_OUT, hidden_size), device=x.device, dtype=torch.float32)
        BLOCK_H = 16
        grid2 = (triton.cdiv(L_OUT, BLOCK_L), triton.cdiv(hidden_size, BLOCK_H))
        _mm_kernel[grid2](
            a, self.weight, self.bias, result,
            L_OUT, out_channels, hidden_size,
            BLOCK_L=BLOCK_L,
            BLOCK_H=BLOCK_H,
        )
        return result
