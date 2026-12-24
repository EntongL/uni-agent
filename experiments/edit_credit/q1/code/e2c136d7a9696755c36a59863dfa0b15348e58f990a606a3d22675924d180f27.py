import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    dim_size,
    block_dim: tl.constexpr,
    block_rows: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * block_rows
    row_off = row0 + tl.arange(0, block_rows)
    c_off = tl.arange(0, block_dim)

    mask = row_off[:, None] < n_rows
    # x layout: [B, C, H, W]; row = (B, H, W) triple, C contiguous.
    # offset(row, c) = row * dim_size + c
    offs = row_off[:, None] * dim_size + c_off[None, :]
    mask2 = mask & (c_off[None, :] < dim_size)

    x = tl.load(x_ptr + offs, mask=mask2, other=float('-inf'))
    t = tl.math.tanh(x)
    tmax = tl.max(t, axis=1)
    e = tl.exp(t - tmax[:, None])
    denom = tl.sum(e, axis=1)
    p = e / denom[:, None]
    tl.store(out_ptr + offs, p, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x2d = x.reshape(-1, C)
        n_rows = x2d.shape[0]
        out = torch.empty_like(x)
        out2d = out.reshape(-1, C)

        block_dim = triton.next_power_of_2(C)
        block_rows = 128
        grid = (triton.cdiv(n_rows, block_rows),)
        _tanh_softmax_kernel[grid](x2d, out2d, n_rows, C, block_dim=block_dim, block_rows=block_rows)
        return out
