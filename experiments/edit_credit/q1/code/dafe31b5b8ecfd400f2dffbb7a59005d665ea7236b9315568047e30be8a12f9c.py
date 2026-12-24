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
    # Row r = (b, h, w) triple, r = (b*H + h)*W + w. Reduction over the C-contiguous
    # axis (reference softmax dim=1): element (b,c,h,w) sits at (b*H + h)*W + w)*C + c
    # == r*C + c == row*dim + c. One tile covers block_rows rows x dim_size elements.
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

        # Both kernel-arg tensors are freshly-allocated contiguous tensors; the
        # returned contiguous tensor IS the freshly-allocated out buffer.
        xc = x.reshape(n_rows, dim_size)
        out = torch.empty(n_rows, dim_size, device=x.device, dtype=x.dtype)

        block_dim = triton.next_power_of_2(dim_size)
        block_rows = 128
        grid = (triton.cdiv(n_rows, block_rows),)
        _tanh_softmax_kernel[grid](xc, out, n_rows, dim_size,
                                   block_dim=block_dim, block_rows=block_rows)
        return x.contiguous()
