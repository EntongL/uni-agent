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
    row_stride,
    block_dim: tl.constexpr,
    block_rows: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * block_rows
    row_off = row0 + tl.arange(0, block_rows)
    c_off = tl.arange(0, block_dim)

    mask = row_off[:, None] < n_rows
    offs = row_off[:, None] * row_stride + c_off[None, :]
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
        # Softmax over the permuted contiguous axis [B, H, W, C] == reference softmax dim=1.
        xp = x.permute(0, 2, 3, 1)  # [B, H, W, C]
        n_rows = xp.shape[0] * xp.shape[1] * xp.shape[2]
        dim_size = xp.shape[3]
        row_stride = xp.stride(3)

        out_p = torch.empty(B, H, W, C, device=x.device, dtype=x.dtype)

        block_dim = triton.next_power_of_2(dim_size)
        block_rows = 128
        grid = (triton.cdiv(n_rows, block_rows),)
        _tanh_softmax_kernel[grid](
            xp, out_p, n_rows, dim_size, row_stride,
            block_dim=block_dim, block_rows=block_rows,
        )
        return out_p.permute(0, 3, 1, 2)
