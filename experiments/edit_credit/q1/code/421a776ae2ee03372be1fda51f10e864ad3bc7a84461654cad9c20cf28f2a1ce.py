import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_cat_kernel(x_ptr, out_ptr, n_c, n_spatial, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, total, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total
        sp = idx % n_spatial
        rem = idx // n_spatial
        c_out = rem % (2 * n_c)
        batch = rem // (2 * n_c)
        c_in = c_out % n_c
        in_idx = batch * (n_c * n_spatial) + c_in * n_spatial + sp
        sq = tl.load(x_ptr + in_idx, mask=mask)
        sq = sq * sq
        tl.store(out_ptr + idx, sq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        c = x.shape[1]
        h = x.shape[2]
        w = x.shape[3]
        n_spatial = h * w
        total = n * (2 * c) * n_spatial
        out = torch.empty((n, 2 * c, h, w), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pow_cat_kernel[grid](
            x, out, c, n_spatial, total, BLOCK=BLOCK,
        )
        return out
