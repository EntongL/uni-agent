import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_log1p_kernel(x_ptr, out_ptr, n, epsilon, BLOCK: tl.constexpr):
    # Single block covers the whole (small) tensor.
    # torch.nonzero(x) returns the flat indices of nonzero elements.
    # Result = log1p(index + epsilon) for each nonzero index.
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    nz = x != 0
    # compact position among nonzero elements
    cnt = tl.cumsum(nz.to(tl.int32), axis=0)
    out_idx = cnt - 1
    # log1p(v) = log(1 + v); v = index + epsilon
    val = tl.log(offs.to(tl.float32) + 1.0 + epsilon)
    tl.store(out_ptr + out_idx, val, mask=nz)


class ModelNew(nn.Module):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(n, dtype=torch.float32, device=x.device)
        BLOCK = 128
        grid = (1,)
        _nonzero_log1p_kernel[grid](x, out, n, self.epsilon, BLOCK=BLOCK)
        count = torch.count_nonzero(x)
        return out[:count]
