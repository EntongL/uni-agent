import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(
    x_ptr, out_ptr, bias_ptr,
    N, HW,
    BLOCK: tl.constexpr,
):
    # x: [batch, in_features, height, width]
    # out: [batch, 1, 1, 1]
    # out[b] = sum over (in_features, height, width) of tanh(x[b, ...]) + bias
    b = tl.program_id(0)
    base = x_ptr + b * N * HW
    total = tl.zeros((1,), dtype=tl.float32)
    for i in range(0, N * HW, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        mask = idx < N * HW
        vals = tl.load(base + idx, mask=mask, other=0.0)
        vals = tl.exp(vals) - tl.exp(-vals)
        vals = vals / (tl.exp(vals) + tl.exp(-vals))
        total += tl.sum(vals)
    bias = tl.load(bias_ptr)
    tl.store(out_ptr + b, total + bias)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        n = self.in_features
        hw = x.shape[2] * x.shape[3]
        out = torch.empty((batch, 1, 1, 1), device=x.device, dtype=torch.float32)
        block = 4096
        _tanh_sum_bias_kernel[(batch,)](
            x, out, self.bias, n, hw, BLOCK=block,
        )
        return out
