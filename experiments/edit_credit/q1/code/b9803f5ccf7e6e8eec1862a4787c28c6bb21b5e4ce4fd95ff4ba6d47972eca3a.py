import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(x_ptr, w_ptr, out_ptr, N, in_features, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    col = offs % in_features
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    ex = tl.exp(x).to(tl.float32)
    w = tl.load(w_ptr + col, mask=mask, other=0.0)
    y = tl.where(ex > 0.0, ex, w * ex)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        # Match nn.PReLU default initialization (constant 0.25).
        self.prelu_weight = nn.Parameter(torch.full((in_features,), 0.25))
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_prelu_kernel[grid](x, self.prelu_weight, out, N, self.in_features,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
