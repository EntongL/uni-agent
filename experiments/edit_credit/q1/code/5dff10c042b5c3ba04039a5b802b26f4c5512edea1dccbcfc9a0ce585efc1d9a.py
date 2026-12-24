import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr,
                         dim, N, S,
                         BLOCK_S: tl.constexpr):
    # x: shape (N, S), compute softmax over the last dim (S), then mean over it.
    # out: shape (N,)
    row = tl.program_id(0)
    base = x_ptr + row * S
    offs = tl.arange(0, BLOCK_S)
    mask = offs < S
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    mean_val = s / S

    out = out_ptr + row
    tl.store(out, mean_val)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if x.dim() == 2:
            N, S = x.shape
            if self.dim == 1:
                # softmax over last dim, mean over last dim -> (N,)
                out = torch.empty((N,), device=x.device, dtype=x.dtype)
                BLOCK_S = triton.next_power_of_2(S)
                _softmax_mean_kernel[(N,)](x, out, self.dim, N, S, BLOCK_S=BLOCK_S)
                return out
            elif self.dim == 0:
                # softmax over first dim (N), mean over first dim -> (S,)
                out = torch.empty((S,), device=x.device, dtype=x.dtype)
                _softmax_mean_col_kernel[(S,)](x, out, self.dim, N, S)
                return out
            else:
                x_s = torch.softmax(x, dim=self.dim)
                return torch.mean(x_s, dim=self.dim)
        else:
            # general fallback for non-2D shapes
            x_s = torch.softmax(x, dim=self.dim)
            return torch.mean(x_s, dim=self.dim)


@triton.jit
def _softmax_mean_col_kernel(x_ptr, out_ptr, dim, N, S):
    # x: (N, S); softmax over dim 0 (N), mean over dim 0 -> (S,)
    col = tl.program_id(0)
    offs = tl.arange(0, 64)
    x = tl.load(x_ptr + offs * S + col, mask=offs < N, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    mean_val = s / N
    tl.store(out_ptr + col, mean_val)
