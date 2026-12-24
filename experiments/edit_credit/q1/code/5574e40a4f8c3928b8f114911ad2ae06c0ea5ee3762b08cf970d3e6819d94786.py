import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(X, Out, M, W, P, BLOCK_W: tl.constexpr):
    r = tl.program_id(0)
    rows = tl.arange(0, M)
    cols = tl.arange(0, BLOCK_W)
    mask = (cols < W) & (cols >= rows[:, None])
    ptrs = X + (r * M + rows[:, None]) * W + cols[None, :]
    vals = tl.load(ptrs, mask=mask, other=0.0)
    acc = tl.sum(tl.abs(vals) ** P, axis=1)
    acc = tl.sqrt(acc)
    tl.store(Out + r * M + rows, acc)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = float(norm_p)

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 2:
            M = x.shape[0]
            W = x.shape[1]
            x2d = x
        else:
            B = x.shape[0]
            M = x.shape[1]
            W = x.shape[2]
            x2d = x.reshape(B * M, W)
        out = torch.empty(x2d.shape[0], M, device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(W)
        _triu_norm_kernel[(x2d.shape[0],)](x2d, out, M, W, self.norm_p, BLOCK_W)
        if ndim == 2:
            return out
        return out.reshape(B, M)
