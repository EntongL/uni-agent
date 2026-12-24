import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_inference_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    num_spatial, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * num_spatial
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    rm = tl.load(running_mean_ptr + c)
    rv = tl.load(running_var_ptr + c)
    rstd = 1.0 / tl.sqrt(rv + eps)
    for start in range(0, num_spatial, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < num_spatial
        v = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        y = (v - rm) * rstd * w + b
        tl.store(out_ptr + base + offs, y, mask=mask)


def _batch_norm_inference(x, weight, bias, running_mean, running_var, eps):
    N, C, H, W = x.shape
    out = torch.empty_like(x)
    num_spatial = H * W
    grid = (C,)
    _bn_inference_kernel[grid](
        x, out, weight, bias, running_mean, running_var,
        num_spatial, eps,
        BLOCK=1024,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('rm1', torch.zeros(num_features1))
        self.register_buffer('rv1', torch.ones(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))
        self.register_buffer('rm2', torch.zeros(num_features2))
        self.register_buffer('rv2', torch.ones(num_features2))

    def forward(self, x1, x2):
        y1 = _batch_norm_inference(x1, self.w1, self.b1, self.rm1, self.rv1, self.eps)
        y2 = _batch_norm_inference(x2, self.w2, self.b2, self.rm2, self.rv2, self.eps)
        return torch.cat([y1, y2], dim=1)
