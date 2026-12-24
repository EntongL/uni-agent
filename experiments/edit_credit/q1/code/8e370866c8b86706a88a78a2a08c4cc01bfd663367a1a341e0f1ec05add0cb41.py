import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w_ptr, out_ptr,
                  n_total, in_features,
                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_total

    # feature (channel) index = position in the last (in_features) dim
    feat = offs % in_features
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + feat, mask=mask)

    # torch.exp semantics: positive -> x, else w * x
    exp_x = tl.exp(x)
    out = tl.where(exp_x > 0, exp_x, w * exp_x)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.prelu.weight
        n_total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_total, BLOCK_SIZE),)
        out = torch.empty_like(x)
        _prelu_kernel[grid](x, w, out, n_total, self.in_features, BLOCK_SIZE=BLOCK_SIZE)
        return out
