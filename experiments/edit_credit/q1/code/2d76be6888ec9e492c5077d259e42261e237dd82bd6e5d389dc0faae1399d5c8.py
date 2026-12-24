import torch
import triton
import triton.language as tl


@triton.jit
def _sort_rows_kernel(X, N, W, BLOCK_N: tl.constexpr, BLOCK_W: tl.constexpr):
    offs_n = tl.arange(0, BLOCK_N)
    offs_w = tl.arange(0, BLOCK_W)
    mask_n = offs_n < N
    mask_w = offs_w < W
    mask = mask_n[:, None] & mask_w[None, :]
    x = tl.load(X + offs_n[:, None] * W + offs_w[None, :], mask=mask, other=float('inf'))
    rank = tl.sum(tl.where(x[:, None, :] < x[None, :, :], 1, 0), axis=2)
    order = tl.argmax(tl.where(rank[:, None, :] == offs_n[None, :, None], 0, -1), axis=2)
    result = tl.gather(x, tl.trans(order), axis=0)
    tl.store(X + offs_n[:, None] * W + offs_w[None, :], result, mask=mask)


@triton.jit
def _repeat_kernel(X, Out, W, R, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // R
    rep = pid % R
    offs_w = tl.arange(0, BLOCK_W)
    mask = offs_w < W
    vals = tl.load(X + row * W + offs_w, mask=mask, other=0.0)
    tl.store(Out + (row * R + rep) * W + offs_w, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, W = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, W), device=x.device, dtype=x.dtype)
        _sort_rows_kernel[(1,)](x, N, W, BLOCK_N=64, BLOCK_W=128)
        _repeat_kernel[(N * R,)](x, out, W, R, BLOCK_W=128)
        return out
