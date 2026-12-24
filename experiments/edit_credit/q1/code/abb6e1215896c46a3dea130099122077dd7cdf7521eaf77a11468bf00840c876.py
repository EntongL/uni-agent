import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_unsqueeze_kernel(X, Out, dim, R, C, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if dim == 0:
        # softmax over dim 0 (R elements) for each column c
        # output shape (1, R, C): out[0, r, c]
        c = row
        offs = tl.arange(0, BLOCK)
        mask = offs < R
        x = tl.load(X + offs * C + c, mask=mask, other=float('-inf'))
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        s = tl.sum(e, axis=0)
        out = e / s
        # store to Out[0, r, c] = Out_flat[r * C + c]
        tl.store(Out + offs * C + c, out, mask=mask)
    else:
        # softmax over dim 1 (C elements) for each row r
        # output shape (R, C, 1): out[r, c, 0]
        r = row
        offs = tl.arange(0, BLOCK)
        mask = offs < C
        x = tl.load(X + r * C + offs, mask=mask, other=float('-inf'))
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        s = tl.sum(e, axis=0)
        out = e / s
        # store to Out[r, c, 0] = Out_flat[r * C + c]
        tl.store(Out + r * C + offs, out, mask=mask)


def _softmax_unsqueeze(x, dim):
    R, C = x.shape[0], x.shape[1]
    if dim == 0:
        out_shape = (1, R, C)
        grid = (C,)
    else:
        out_shape = (R, C, 1)
        grid = (R,)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    max_dim = max(R, C)
    BLOCK = 1
    while BLOCK < max_dim:
        BLOCK *= 2
    _softmax_unsqueeze_kernel[grid](x, out, dim, R, C, BLOCK=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return _softmax_unsqueeze(x, self.dim)
