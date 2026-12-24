import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_nansum_kernel(x, weight, bias_linear, bias_out, out,
                               batch_size, in_channels, out_channels,
                               BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    row = tl.program_id(0)
    x_row_start = x + row * in_channels
    # accumulate over out_channels, summing GELU(linear) for this row
    acc = tl.zeros((BLOCK_OUT,), dtype=x.dtype)
    # process output channels in blocks
    for oc_start in tl.range(0, out_channels, BLOCK_OUT):
        oc_offsets = oc_start + tl.arange(0, BLOCK_OUT)
        # linear projection: sum over in_channels of x[row, ic] * weight[oc, ic]
        dot = tl.zeros((BLOCK_OUT,), dtype=x.dtype)
        for ic_start in tl.range(0, in_channels, BLOCK_IN):
            ic_offsets = ic_start + tl.arange(0, BLOCK_IN)
            x_vals = tl.load(x_row_start + ic_offsets)  # (BLOCK_IN,)
            # weight is (out_channels, in_channels), weight[oc, ic]
            w_ptrs = weight + oc_offsets[:, None] * in_channels + ic_offsets[None, :]
            w_vals = tl.load(w_ptrs)  # (BLOCK_OUT, BLOCK_IN)
            dot += tl.sum(w_vals * x_vals[None, :], 1)
        # add linear bias (shape out_channels)
        lin_bias = tl.load(bias_linear + oc_offsets)
        dot += lin_bias
        # GELU
        # standard GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        gelu = 0.5 * dot * (1 + tl.erf(dot / tl.sqrt(2.0)))
        acc += gelu
    row_sum = tl.sum(acc)
    bias_val = tl.load(bias_out)
    tl.store(out + row, row_sum + bias_val)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias_shape: tuple):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        out = torch.empty((batch_size,), device=x.device, dtype=x.dtype)
        _linear_gelu_nansum_kernel[(batch_size,)](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            batch_size, self.in_channels, self.out_channels,
            BLOCK_IN=32, BLOCK_OUT=16,
        )
        return out
