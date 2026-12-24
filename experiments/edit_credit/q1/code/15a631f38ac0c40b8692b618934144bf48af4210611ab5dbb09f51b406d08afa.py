import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_hardtanh_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr, running_mean_ptr,
                         running_var_ptr, total_elems, num_spatial, eps, alpha,
                         BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = BLOCK * tl.num_programs(0)
    for off in range(0, total_elems, stride):
        idx = pid * BLOCK + off + tl.arange(0, BLOCK)
        mask = idx < total_elems
        v = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        c = (idx // num_spatial)
        w = tl.load(weight_ptr + c, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(bias_ptr + c, mask=mask, other=0.0).to(tl.float32)
        rm = tl.load(running_mean_ptr + c, mask=mask, other=0.0).to(tl.float32)
        rv = tl.load(running_var_ptr + c, mask=mask, other=1.0).to(tl.float32)
        rstd = 1.0 / tl.sqrt(rv + eps)
        y = (v - rm) * rstd * w + b
        y = tl.minimum(tl.maximum(y, -alpha), alpha)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super(ModelNew, self).__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.alpha = alpha
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        total_elems = x.numel()
        num_spatial = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        BLOCK = 4096
        grid = (256,)
        _bn_hardtanh_kernel[grid](
            x, out,
            self.batchnorm.weight, self.batchnorm.bias,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            total_elems, num_spatial, self.eps, self.alpha,
            BLOCK=BLOCK,
        )
        return out
