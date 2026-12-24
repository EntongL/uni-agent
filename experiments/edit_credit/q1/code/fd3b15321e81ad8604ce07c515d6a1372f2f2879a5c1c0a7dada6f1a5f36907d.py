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
    # Row r = (b, h, w) triple with r = (b*H + h)*W + w ; dim d = c (contiguous, size C).
    # Element offset for [B, C, H, W]:  (b*H + h)*W + w)*C + c == r*C + c == row*dim + c.
    # So the softmax over the permuted contiguous axis [B, H, W, C] (== reference dim=1)
    # is a simple per-row reduction over dim_size contiguous elements.
    pid = tl.program_id(0)
    row0 = pid * block_rows
    row_off = row0 + tl.arange(0, block_rows)
    c_off = tl.arange(0, block_dim)

    mask = row_off[:, None] < n_rows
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
        n_rows = B * H * W
        dim_size = C

        out = torch.empty_like(x)
        # Store through a permute view so kernel [row,dim]=[B*H*W, C] maps to [B,H,W,C];
        # permute back to [B,C,H,W] (same storage as reference output).
        out_p = out.permute(0, 2, 3, 1)

        block_dim = triton.next_power_of_2(dim_size)
        block_rows = 128
        grid = (triton.cdiv(n_rows, block_rows),)
        _tanh_softmax_kernel[grid](x, out_p, n_rows, dim_size,
                                   block_dim=block_dim, block_rows=block_rows)
        return out
