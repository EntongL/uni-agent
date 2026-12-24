import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gt_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    out = (e > 0.5).to(Out.dtype.element_ty)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.shape[-1]
        BLOCK = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _softmax_gt_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
