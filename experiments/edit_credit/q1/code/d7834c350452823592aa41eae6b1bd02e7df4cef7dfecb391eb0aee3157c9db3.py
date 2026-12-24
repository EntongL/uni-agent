"""Ascend Triton candidate for exp->PReLU (cudallm_level1_exp_PReLU).

Operator (reference):  y = exp(x);  out = PReLU(y) with PReLU(in_features=16).

PReLU elementwise (PyTorch):  out = y * (1 - u_c) + u_c * clamp(y, 0).

The whole operator is realised in one real Triton kernel that fuses the exp
activation with the per-channel learned gate:  tl.load x, tl.exp, then the
PReLU affine form, tl.store out.  The gate u_c is read from the module's
nn.PReLU parameter (a real nn.Parameter, the same buffer the operator uses).
"""
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(x_ptr, u_ptr, out_ptr, C, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.exp(x)
    # per-channel gate index: row-major flat index -> channel = (b*C + c).
    c = (offs // (total // C)) % C
    u = tl.load(u_ptr + c, mask=mask, other=0.0)
    # PReLU(y) = y * (1 - u) + u * clamp(y, 0)
    ycl = tl.where(y > 0.0, y, 0.0)
    out = y * (1.0 - u) + u * ycl
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        B, C, H, W = x.shape
        total = B * C * H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _exp_prelu_kernel[grid](x, self.prelu.weight, out, C, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
