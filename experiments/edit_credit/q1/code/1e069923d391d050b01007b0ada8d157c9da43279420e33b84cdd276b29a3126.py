import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_eval_xor_kernel(
    x_ptr, other_ptr, out_ptr,
    running_mean_ptr, running_var_ptr,
    weight_ptr, bias_ptr,
    numel, C, eps,
    HW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    ch = (offs // HW) % C
    rm = tl.load(running_mean_ptr + ch, mask=mask, other=0.0)
    rv = tl.load(running_var_ptr + ch, mask=mask, other=1.0)
    w_c = tl.load(weight_ptr + ch, mask=mask, other=1.0)
    b_c = tl.load(bias_ptr + ch, mask=mask, other=0.0)
    rstd = tl.rsqrt(rv + eps)
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = (vals - rm) * rstd * w_c + b_c
    other = tl.load(other_ptr + offs, mask=mask, other=0).to(tl.int32)
    result = (normed.to(tl.int32) ^ other).to(tl.float32)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other = nn.Parameter(torch.randn(other_shape))
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        b, c, h, w = x.shape
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK = 4096
        grid = (triton.cdiv(numel, BLOCK),)
        _bn2d_eval_xor_kernel[grid](
            x, self.other, out,
            self.running_mean, self.running_var,
            self.weight, self.bias,
            numel, c, self.eps,
            HW=h * w,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
