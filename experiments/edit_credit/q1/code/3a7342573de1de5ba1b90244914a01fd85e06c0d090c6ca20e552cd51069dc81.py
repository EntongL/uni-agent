import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_gelu_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    batch, num_features, height, width, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    hw = height * width
    total = batch * hw

    w_c = tl.load(weight_ptr + c).to(tl.float32)
    b_c = tl.load(bias_ptr + c).to(tl.float32)
    rm_c = tl.load(running_mean_ptr + c).to(tl.float32)
    rv_c = tl.load(running_var_ptr + c).to(tl.float32)
    rstd = tl.math.rsqrt(rv_c + eps)

    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        b = offs // hw
        rem = offs % hw
        flat_idx = (b * num_features + c) * hw + rem
        vals = tl.load(x_ptr + flat_idx, mask=mask, other=0.0).to(tl.float32)
        normalized = (vals - rm_c) * rstd * w_c + b_c
        gelu = 0.5 * normalized * (1.0 + tl.math.erf(normalized * 0.7071067811865476))
        tl.store(out_ptr + flat_idx, gelu.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_features, eps, momentum):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features, eps=eps, momentum=momentum)
        self.gelu = nn.GELU()
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        batch, num_features, height, width = x.shape
        weight = self.bn.weight
        bias = self.bn.bias
        grid = (num_features,)

        _bn_gelu_kernel[grid](
            x, weight, bias, self.bn.running_mean, self.bn.running_var, out,
            batch, num_features, height, width, self.eps,
            BLOCK=1024,
        )
        return out
