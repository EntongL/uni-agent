import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_min_kernel(x_ptr, w_ptr, out_ptr,
                      C, S,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (C * S)
    x = tl.load(x_ptr + offs, mask=mask)
    c = (offs // S) % C
    w = tl.load(w_ptr + c, mask=mask)
    prelu = tl.where(x > 0, x, w * x)
    res = tl.minimum(prelu, x)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, num_features):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)
        self.num_features = num_features

    def forward(self, x):
        x = x.contiguous()
        C = self.num_features
        S = x.numel() // C
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(C * S, BLOCK_SIZE),)
        _prelu_min_kernel[grid](x, self.prelu.weight, out, C, S, BLOCK_SIZE=BLOCK_SIZE)
        return out
