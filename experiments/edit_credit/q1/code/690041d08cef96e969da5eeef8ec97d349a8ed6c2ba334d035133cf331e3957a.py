import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(x_ptr, w_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    w = tl.load(w_ptr + (offs % N), mask=mask)
    e = tl.exp(x)
    res = tl.where(e > 0, e, w * e)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        in_features = self.prelu.weight.shape[0]
        w = self.prelu.weight
        if w.device != x.device:
            w = w.to(x.device)
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _exp_prelu_kernel[grid](x, w, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
