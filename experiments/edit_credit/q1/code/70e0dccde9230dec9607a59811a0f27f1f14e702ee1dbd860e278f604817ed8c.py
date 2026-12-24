import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(x_ptr, w_ptr, out_ptr, total, in_features, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total
    xf = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    ef = tl.exp(xf)
    w = tl.load(w_ptr + (offsets % in_features), mask=mask).to(tl.float32)
    y = tl.where(ef > 0, ef, w * ef)
    y = tl.where(mask, y, 0.0)
    tl.store(out_ptr + offsets, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        in_features = self.in_features
        x = x.contiguous()
        total = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _prelu_exp_kernel[grid](x, self.prelu.weight, out, total, in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
