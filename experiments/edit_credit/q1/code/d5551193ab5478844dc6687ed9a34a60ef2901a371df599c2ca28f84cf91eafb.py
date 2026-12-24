import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instancenorm3d_kernel(
    x_ptr, bias_ptr, out_ptr,
    C, D, H, W,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) instance.
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    # base offset for this instance: x[b, c, :, :, :]
    base = (b * C + c) * D * H * W
    n = D * H * W

    # First pass: compute mean and variance over the instance.
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        total += vals
        total_sq += vals * vals

    mean = tl.sum(total) / n
    var = tl.sum(total_sq) / n - mean * mean
    rstd = tl.math.rsqrt(var + 1e-5)

    # Second pass: normalize and subtract bias.
    bias = tl.load(bias_ptr + c).to(tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        norm = (vals - mean) * rstd
        result = norm - bias
        tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, bias_shape):
        super().__init__()
        self.channels = channels
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, C, D, H, W = x.shape
        out = torch.empty_like(x)
        grid = (B * C,)
        _instancenorm3d_kernel[grid](
            x, self.bias, out,
            C, D, H, W,
            BLOCK=1024,
        )
        return out
