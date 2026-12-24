import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_clamp_kernel(
    x_ptr, weight_ptr, bias_ptr, mean_ptr, rstd_ptr, out_ptr,
    N, C, HW,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    w = tl.load(weight_ptr + c).to(tl.float32)
    b = tl.load(bias_ptr + c).to(tl.float32)
    mean = tl.load(mean_ptr + c).to(tl.float32)
    rstd = tl.load(rstd_ptr + c).to(tl.float32)
    total_elems = N * HW
    for start in range(0, total_elems, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total_elems
        n = offs // HW
        i = offs % HW
        idx = n * (C * HW) + c * HW + i
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * w + b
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
        xm = x.view(N, C, -1)
        mean = xm.mean(dim=(0, 2))
        var = xm.var(dim=(0, 2), unbiased=False)
        rstd = torch.rsqrt(var + self.eps)
        out = torch.empty_like(x)
        _bn2d_clamp_kernel[(C,)](
            x,
            self.batchnorm.weight,
            self.batchnorm.bias,
            mean,
            rstd,
            out,
            N, C, H * W,
            BLOCK=1024,
        )
        return out
