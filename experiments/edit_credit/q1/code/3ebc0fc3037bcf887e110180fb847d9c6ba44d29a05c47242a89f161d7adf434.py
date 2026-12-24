import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_apply_xor_kernel(
    x_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr, other_ptr,
    out_ptr, num_channels, n_per_ch, eps,
    BLOCK: tl.constexpr,
):
    ch = tl.program_id(0)
    base = ch * n_per_ch
    total = n_per_ch

    mean_c = tl.load(mean_ptr + ch).to(tl.float32)
    var_c = tl.load(var_ptr + ch).to(tl.float32)
    scale = 1.0 / tl.sqrt(var_c + eps)
    w = tl.load(weight_ptr + ch)
    b = tl.load(bias_ptr + ch)

    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        norm = (v - mean_c) * scale
        norm = norm * w + b
        xint = norm.to(tl.int32)
        o = tl.load(other_ptr + base + idx, mask=mask, other=0).to(tl.int32)
        res = xint ^ o
        tl.store(out_ptr + base + idx, res.to(tl.float32), mask=mask)


def _forward(x, bn, other):
    # Compute BatchNorm stats using PyTorch for exact numerical match
    if bn.training:
        # Training mode: compute batch stats
        mean = x.mean(dim=[0, 2, 3], keepdim=True)
        var = x.var(dim=[0, 2, 3], unbiased=True, keepdim=True)
        mean_c = mean.squeeze(0).squeeze(2).squeeze(3)
        var_c = var.squeeze(0).squeeze(2).squeeze(3)
    else:
        mean_c = bn.running_mean
        var_c = bn.running_var

    out = torch.empty_like(x)
    num_channels = x.shape[1]
    n_per_ch = x.shape[0] * x.shape[2] * x.shape[3]
    grid = (num_channels,)
    _bn_apply_xor_kernel[grid](
        x, mean_c, var_c, bn.weight, bn.bias, other, out,
        num_channels, n_per_ch, bn.eps,
        BLOCK=8192,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        return _forward(x, self.batch_norm, self.other)
