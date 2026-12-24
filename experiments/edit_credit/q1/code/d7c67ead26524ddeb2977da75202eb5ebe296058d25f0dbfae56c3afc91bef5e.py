import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mm_bias_kernel(
    a_ptr, w_ptr, b_ptr, out_ptr,
    L, out_channels, hidden_size,
    BLOCK_L: tl.constexpr,
):
    # a: [L, out_channels]  (conv output transposed, contiguous)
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
        # x: [batch, in_channels, sequence_length]
        # Use only first batch element, matching reference
        x0 = x[0]  # [in_channels, sequence_length]
        conv_out = self.conv1d(x0.unsqueeze(0)).squeeze(0)  # [out_channels, L_OUT]
        L_OUT = conv_out.shape[1]
        out_channels = self.out_channels
        hidden_size = self.hidden_size

        # Transpose to [L_OUT, out_channels] for the mm
        a = conv_out.t().contiguous()
        result = torch.empty((L_OUT, hidden_size), device=x.device, dtype=torch.float32)
        BLOCK_L = 32
        grid = (triton.cdiv(L_OUT, BLOCK_L),)
        _mm_bias_kernel[grid](
            a, self.weight, self.bias, result,
            L_OUT, out_channels, hidden_size,
            BLOCK_L=BLOCK_L,
        )
        return result
