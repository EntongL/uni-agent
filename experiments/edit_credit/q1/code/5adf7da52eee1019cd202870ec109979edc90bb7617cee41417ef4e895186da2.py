import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_mm_bias_kernel(
    conv_ptr, mm_w_ptr, mm_b_ptr, out_ptr,
    L_OUT, out_channels, hidden_size,
    BLOCK_L: tl.constexpr,
):
    # conv_ptr: [out_channels, L_OUT]  (raw conv1d output from PyTorch)
    # mm_w: [out_channels, hidden_size]
    # mm_b: [hidden_size]
    # out: [L_OUT, hidden_size]
    #
    # out[l, h] = sum_c conv[c, l] * mm_w[c, h] + mm_b[h]
    # Note: conv is stored as [out_channels, L_OUT], so conv[c, l] = conv_ptr[c * L_OUT + l]

    l0 = tl.program_id(0) * BLOCK_L
    l_off = l0 + tl.arange(0, BLOCK_L)
    l_mask = l_off < L_OUT

    for h in range(hidden_size):
        acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
        for c in range(out_channels):
            # Load conv[c, l] for the block of l positions
            conv_vals = tl.load(conv_ptr + c * L_OUT + l_off, mask=l_mask, other=0.0)
            w_val = tl.load(mm_w_ptr + c * hidden_size + h)
            acc += conv_vals * w_val
        b_val = tl.load(mm_b_ptr + h)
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
        x0 = x[0]  # [in_channels, sequence_length]
        sequence_length = x0.shape[1]
        L_OUT = sequence_length - self.kernel_size + 1
        out_channels = self.out_channels
        hidden_size = self.hidden_size

        # conv1d output: [out_channels, L_OUT]
        conv_out = self.conv1d(x0.unsqueeze(0)).squeeze(0)  # [out_channels, L_OUT]

        result = torch.empty((L_OUT, hidden_size), device=x.device, dtype=torch.float32)
        BLOCK_L = 32
        grid = (triton.cdiv(L_OUT, BLOCK_L),)
        _transpose_mm_bias_kernel[grid](
            conv_out, self.weight, self.bias, result,
            L_OUT, out_channels, hidden_size,
            BLOCK_L=BLOCK_L,
        )
        return result
