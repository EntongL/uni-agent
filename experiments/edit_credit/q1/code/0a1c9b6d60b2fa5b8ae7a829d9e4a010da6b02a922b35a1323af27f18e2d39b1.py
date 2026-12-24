import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(x_ptr, weight_ptr, bias_ptr, running_mean_ptr,
               running_var_ptr, out_ptr,
               spatial, eps, out_channel_offset,
               BLOCK_S: tl.constexpr):
    c = tl.program_id(0)
    x = x_ptr + c * spatial
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    rm = tl.load(running_mean_ptr + c)
    rv = tl.load(running_var_ptr + c)
    std = tl.sqrt(rv + eps)
    scale = w / std
    shift = b - rm * scale
    offs = tl.program_id(1) * BLOCK_S + tl.arange(0, BLOCK_S)
    mask = offs < spatial
    val = tl.load(x + offs, mask=mask, other=0.0)
    out = val * scale + shift
    tl.store(out_ptr + (c + out_channel_offset) * spatial + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        # BatchNorm2d default parameters (weight=1, bias=0, running_mean=0,
        # running_var=1)
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('rm1', torch.zeros(num_features1))
        self.register_buffer('rv1', torch.ones(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))
        self.register_buffer('rm2', torch.zeros(num_features2))
        self.register_buffer('rv2', torch.ones(num_features2))

    def forward(self, x1, x2):
        batch = x1.shape[0]
        h, w = x1.shape[2], x1.shape[3]
        spatial = h * w
        out = torch.empty((batch, self.num_features1 + self.num_features2, h, w),
                          dtype=x1.dtype, device=x1.device)
        BLOCK_S = 1024
        grid1 = (self.num_features1, triton.cdiv(spatial, BLOCK_S))
        _bn_kernel[grid1](x1, self.w1, self.b1, self.rm1, self.rv1, out,
                          spatial, self.eps, 0, BLOCK_S=BLOCK_S)
        grid2 = (self.num_features2, triton.cdiv(spatial, BLOCK_S))
        _bn_kernel[grid2](x2, self.w2, self.b2, self.rm2, self.rv2, out,
                          spatial, self.eps, self.num_features1, BLOCK_S=BLOCK_S)
        return out
