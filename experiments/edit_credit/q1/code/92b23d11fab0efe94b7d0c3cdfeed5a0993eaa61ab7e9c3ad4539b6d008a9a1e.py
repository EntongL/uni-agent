import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C, H, W,
    eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one channel c.
    c = tl.program_id(0)
    # Total elements in this channel: N * H * W
    total = N * H * W
    # Compute mean and variance over the channel (N, H, W)
    # x layout: [N, C, H, W], channel c slice is at offset c * H * W
    base = c * H * W
    # First pass: sum and sum of squares
    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(vals)
        ss += tl.sum(vals * vals)
    mean = s / total
    var = ss / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # Second pass: normalize and store
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        norm = (vals - mean) * rstd
        w = tl.load(weight_ptr + c).to(tl.float32)
        b = tl.load(bias_ptr + c).to(tl.float32)
        out = norm * w + b
        tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (C,)
        _bn2d_kernel[grid](
            x, self.weight, self.bias, out,
            N, C, H, W,
            self.eps,
            BLOCK=1024,
        )
        return out
