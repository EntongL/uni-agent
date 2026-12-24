import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_addcmul_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch, num_features, height, width,
    eps,
    BLOCK: tl.constexpr,
):
    # Each program handles one channel (feature) f.
    # x layout: (batch, num_features, height, width)
    # BatchNorm2d normalizes over (batch, height, width) per channel.
    f = tl.program_id(0)

    hw = height * width
    base = f * hw
    total = batch * hw

    # Compute mean and variance over the (batch * hw) elements for this channel.
    _sum = tl.zeros((), dtype=tl.float32)
    _sum_sq = tl.zeros((), dtype=tl.float32)

    for i in range(0, tl.cdiv(total, BLOCK)):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        _sum += tl.sum(vals)
        _sum_sq += tl.sum(vals * vals)

    mean = _sum / total
    var = _sum_sq / total - mean * mean
    rstd = tl.rsqrt(var + eps)

    w = tl.load(weight_ptr + f)
    b = tl.load(bias_ptr + f)

    for i in range(0, tl.cdiv(total, BLOCK)):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        y = (vals - mean) * rstd * w + b
        out = y + y * y
        tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        batch = x.shape[0]
        num_features = self.num_features
        height = x.shape[2]
        width = x.shape[3]
        BLOCK = 4096
        grid = (num_features,)
        _batchnorm_addcmul_kernel[grid](
            x, self.batch_norm.weight, self.batch_norm.bias, out,
            batch, num_features, height, width,
            self.eps,
            BLOCK=BLOCK,
        )
        return out
