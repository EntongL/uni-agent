import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_mm_kernel(
    x_ptr, conv_w_ptr, conv_b_ptr, mm_w_ptr, mm_b_ptr, out_ptr,
    in_channels, out_channels, sequence_length, kernel_size,
    L_OUT, hidden_size,
    BLOCK_L: tl.constexpr,
):
    # x: [in_channels, sequence_length]
    # conv_w: [out_channels, in_channels, kernel_size]
    # conv_b: [out_channels]
    # mm_w: [out_channels, hidden_size]
    # mm_b: [hidden_size]
    # out: [L_OUT, hidden_size]
    #
    # out[l, h] = sum_c (conv_out[c, l] * mm_w[c, h]) + mm_b[h]
    # conv_out[c, l] = sum_{ic, k} conv_w[c, ic, k] * x[ic, l + k] + conv_b[c]

    l0 = tl.program_id(0) * BLOCK_L
    l_off = l0 + tl.arange(0, BLOCK_L)
    l_mask = l_off < L_OUT

    # Compute conv_out for all out_channels: [out_channels, BLOCK_L]
    # Then compute mm: out[l, h] = sum_c conv_out[c, l] * mm_w[c, h] + mm_b[h]
    # We loop over hidden_size since it's small
    for h in range(hidden_size):
        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
        for c in range(out_channels):
            # compute conv_out[c, l] for this l block
            conv_acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
            for ic in range(in_channels):
                for k in range(kernel_size):
                    x_vals = tl.load(x_ptr + ic * sequence_length + (l_off + k),
                                     mask=l_mask, other=0.0)
                    w_val = tl.load(conv_w_ptr + (c * in_channels + ic) * kernel_size + k)
                    conv_acc += w_val * x_vals
            conv_b_val = tl.load(conv_b_ptr + c)
            conv_acc += conv_b_val
            # mm_w[c, h]
            mm_w_val = tl.load(mm_w_ptr + c * hidden_size + h)
            acc += conv_acc * mm_w_val
        mm_b_val = tl.load(mm_b_ptr + h)
        acc += mm_b_val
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
        x = x[0].contiguous()  # first batch: [in_channels, sequence_length]
        sequence_length = x.shape[1]
        L_OUT = sequence_length - self.kernel_size + 1
        out_channels = self.out_channels
        hidden_size = self.hidden_size

        result = torch.empty((L_OUT, hidden_size), device=x.device, dtype=torch.float32)
        BLOCK_L = 32
        grid = (triton.cdiv(L_OUT, BLOCK_L),)
        _conv1d_mm_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias,
            self.weight, self.bias, result,
            self.in_channels, out_channels, sequence_length, self.kernel_size,
            L_OUT, hidden_size,
            BLOCK_L=BLOCK_L,
        )
        return result
