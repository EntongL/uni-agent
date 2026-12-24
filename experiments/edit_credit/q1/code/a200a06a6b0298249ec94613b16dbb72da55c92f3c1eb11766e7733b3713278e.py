import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_clamp_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, out_ptr,
    C, HW, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    rm = tl.load(running_mean_ptr + c).to(tl.float32)
    rv = tl.load(running_var_ptr + c).to(tl.float32)
    rstd = tl.math.rsqrt(rv + eps)

    for start in range(0, HW, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < HW
        idx = c * HW + offs
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - rm) * rstd * w + b
        y = tl.minimum(tl.maximum(y, 0.0), 1.0)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        _bn2d_clamp_kernel[(C,)](
            x,
            self.batchnorm.weight,
            self.batchnorm.bias,
            self.batchnorm.running_mean,
            self.batchnorm.running_var,
            out,
            C, H * W, self.eps,
            BLOCK=1024,
        )
        return out
