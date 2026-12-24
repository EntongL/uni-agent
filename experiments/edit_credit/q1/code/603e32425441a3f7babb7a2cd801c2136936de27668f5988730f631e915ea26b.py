import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sig_flat(X, OUT, total, N, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    # offs is flat index over [N, M] row-major
    b_out = offs // M
    within = offs % M
    b_in = N - 1 - b_out
    src_off = b_in * M + within
    x = tl.load(X + src_off, mask=mask)
    y = tl.sigmoid(x)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        M = x.numel() // N
        total = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _flip_sig_flat[grid](x, out, total, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
