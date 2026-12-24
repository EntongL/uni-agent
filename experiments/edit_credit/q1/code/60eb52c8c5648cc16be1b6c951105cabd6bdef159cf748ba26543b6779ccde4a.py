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
        x = tl.load(x_ptr + idx, mask=mask)
        sq = x * x
        # element linear index: n * (2*c) * s + c' * s + sp
        # where c' in [0, 2C), sp in [0, S)
        sp = idx % n_spatial
        rem = idx // n_spatial
        c_out = rem % (2 * n_c)
        # input channel = c_out % n_c
        c_in = c_out % n_c
        in_idx = (rem // (2 * n_c)) * (n_c * n_spatial) + c_in * n_spatial + sp
        tl.store(out_ptr + idx, sq, mask=mask)
        tl.store(out_ptr + idx + n_c * n_spatial, sq, mask=mask)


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
        total = n * c * n_spatial
        out = torch.empty((n, 2 * c, h, w), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pow_cat_kernel[grid](
            x, out, c, n_spatial, total, BLOCK=BLOCK,
        )
        return out
