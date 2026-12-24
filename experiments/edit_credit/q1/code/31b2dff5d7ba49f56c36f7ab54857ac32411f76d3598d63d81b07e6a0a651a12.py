import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_apply_xor_kernel(
    x_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr, other_ptr,
    out_ptr, n, hw, eps,
    BLOCK: tl.constexpr,
):
    ch = tl.program_id(0)
    total = n * hw

    mean_c = tl.load(mean_ptr + ch).to(tl.float32)
    var_c = tl.load(var_ptr + ch).to(tl.float32)
    w = tl.load(weight_ptr + ch).to(tl.float32)
    b = tl.load(bias_ptr + ch).to(tl.float32)

    inv_std = 1.0 / tl.sqrt(var_c + eps)
    scale = w * inv_std
    shift = -mean_c * scale + b

    # Channel ch data is strided: batch b, spatial s -> b*(C*hw) + ch*hw + s
    # Iterate over the n*hw elements of this channel in batch-major order.
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        batch = idx // hw
        spatial = idx % hw
        addr = batch * (n * hw) + ch * hw + spatial
        v = tl.load(x_ptr + addr, mask=mask, other=0.0)
        norm = v * scale + shift
        xint = norm.to(tl.int32)
        o = tl.load(other_ptr + addr, mask=mask, other=0).to(tl.int32)
        res = xint ^ o
        tl.store(out_ptr + addr, res.to(tl.float32), mask=mask)


def _forward(x, bn, other):
    if bn.training:
        mean_c = x.mean(dim=[0, 2, 3])
        var_c = x.var(dim=[0, 2, 3], unbiased=True)
    else:
        mean_c = bn.running_mean
        var_c = bn.running_var

    out = torch.empty_like(x)
    n = x.shape[0]
    hw = x.shape[2] * x.shape[3]
    grid = (x.shape[1],)
    _bn_apply_xor_kernel[grid](
        x, mean_c, var_c, bn.weight, bn.bias, other, out,
        n, hw, bn.eps,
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
