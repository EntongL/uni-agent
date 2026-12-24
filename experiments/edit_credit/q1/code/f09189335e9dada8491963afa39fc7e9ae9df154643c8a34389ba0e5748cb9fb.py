import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    # x is (M, N). dim=0: amax over rows keepdim -> (1, N); softmax over dim 0.
    # Single-element softmax is 1.0, so every output element is 1.0.
    j = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    mask = rows < M
    vals = tl.load(x_ptr + rows * N + j, mask=mask, other=0.0)
    m = tl.max(vals, axis=0)
    e = tl.exp(vals - m)
    s = tl.sum(e, axis=0)
    one = (e / s)  # vector of 1.0
    tl.store(out_ptr + rows * N + j, one, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        _amax_softmax_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M)
        return out.squeeze(0) if self.dim == 0 else out
