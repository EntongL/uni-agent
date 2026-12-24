import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    p = (e / s).to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + row * N + offs, tl.cos(p), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        if self.dim == x.dim() - 1:
            N = x.shape[-1]
            rows = x.numel() // N
        else:
            # General fallback for non-last softmax dim: reshape so dim is last.
            N = x.shape[self.dim]
            leading = x.shape[: self.dim]
            trailing = x.shape[self.dim + 1 :]
            x2 = x.reshape(-1, N)
            out2 = torch.empty_like(x2)
            rows = x2.shape[0]
            BLOCK = triton.next_power_of_2(N)
            _softmax_cos_kernel[(rows,)](x2, out2, N, BLOCK_SIZE=BLOCK)
            return out2.reshape(*leading, N, *trailing)
        BLOCK = triton.next_power_of_2(N)
        _softmax_cos_kernel[(rows,)](x, out, N, BLOCK_SIZE=BLOCK)
        return out
