import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, out_ptr,
                          N, C, H, W,
                          BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr,
                          W_C: tl.constexpr):
    n = tl.program_id(0)
    base = n * C * H * W
    w_off = tl.arange(0, W_C)
    for c0 in range(0, C, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_off < C
        for h0 in range(0, H, BLOCK_H):
            h_off = h0 + tl.arange(0, BLOCK_H)
            h_mask = h_off < H
            idx = base + (c_off[:, None] * H + h_off[None, :])[:, :, None] * W + w_off[None, None, :]
            tile = tl.load(x_ptr + idx, mask=c_mask[:, None, None] & h_mask[None, :, None], other=0.0)
            col = tl.sum(tile, axis=0)  # (BLOCK_H, W)
            tl.store(out_ptr + n * H * W + h_off[:, None] * W + w_off[None, :],
                     col, mask=h_mask[:, None])


@triton.jit
def _add_mean_kernel(out_ptr, mean_ptr, total, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    mask = off < total
    vals = tl.load(out_ptr + off, mask=mask, other=0.0)
    m = tl.load(mean_ptr)
    tl.store(out_ptr + off, vals + m, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if len(shape) == 4:
            N, C, H, W = shape
        else:
            N = shape[0]
            C = 1
            H = 1
            W = shape[1]
        out = torch.empty((N, H * W), dtype=x.dtype, device=x.device)
        grid = (N,)
        _flatten_mean_kernel[grid](x, out, N, C, H, W,
                                   BLOCK_C=4, BLOCK_H=4, W_C=W)
        total = N * H * W
        BLOCK = 128
        _add_mean_kernel[(total // BLOCK + 1,)](out, self.mean, total, BLOCK=BLOCK)
        return out
