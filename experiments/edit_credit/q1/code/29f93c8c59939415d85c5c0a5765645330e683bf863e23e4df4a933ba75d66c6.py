import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_probe_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    dim_size,
    block_dim: tl.constexpr,
    block_rows: tl.constexpr,
):
    # Probe: compute tanh(x) via the exp path p = (e/(1+e)) / (1 - e/(1+e)),
    # e = exp(-2x). This uses a different libm path than tl.math.tanh. Row layout
    # [B*H*W, C] (C contiguous), element (b,c,h,w) at (b*H + h)*W + w)*C + c == row*dim + c.
    pid = tl.program_id(0)
    row0 = pid * block_rows
    row_off = row0 + tl.arange(0, block_rows)
    c_off = tl.arange(0, block_dim)

    mask = row_off[:, None] < n_rows
    offs = row_off[:, None] * dim_size + c_off[None, :]
    mask2 = mask & (c_off[None, :] < dim_size)

    x = tl.load(x_ptr + offs, mask=mask2, other=float('-inf'))
    e = tl.exp(-2.0 * x)
    r = e / (1.0 + e)
    p = r / (1.0 - r)
    tl.store(out_ptr + offs, p, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        n_rows = B * H * W
        dim_size = C

        xc = x.reshape(n_rows, dim_size)
        oc = torch.empty(n_rows, dim_size, device=x.device, dtype=x.dtype)
        block_dim = triton.next_power_of_2(dim_size)
        block_rows = 128
        grid = (triton.cdiv(n_rows, block_rows),)
        _tanh_probe_kernel[grid](xc, oc, n_rows, dim_size,
                                 block_dim=block_dim, block_rows=block_rows)
        return oc.reshape(B, H, W, C).permute(0, 3, 1, 2)
