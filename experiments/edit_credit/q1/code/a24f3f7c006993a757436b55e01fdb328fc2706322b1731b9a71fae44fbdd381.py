import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(x_ptr, bias_ptr, out_ptr, H, W, batch_size, INPUT_SIZE):
    pid = tl.program_id(0)
    b = pid // INPUT_SIZE
    i = pid % INPUT_SIZE

    for h in range(H):
        row_start = b * INPUT_SIZE * H * W + i * H * W + h * W
        vals = tl.load(x_ptr + row_start + tl.arange(0, W))
        col_idx = tl.arange(0, W)
        mask = col_idx >= h
        vals = tl.where(mask, vals, 0.0)
        # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        sqrt2_inv = 0.70710678118654752440
        gelu_vals = 0.5 * vals * (1.0 + tl.math.erf(vals * sqrt2_inv))
        bv = tl.load(bias_ptr + i)
        gelu_vals = gelu_vals + bv
        tl.store(out_ptr + row_start + tl.arange(0, W), gelu_vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.height, self.width = 32, 32
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size = x.shape[0]
        grid = (batch_size * self.input_size,)
        _triu_gelu_bias_kernel[grid](x, self.bias, out, self.height, self.width, batch_size, self.input_size)
        return out
