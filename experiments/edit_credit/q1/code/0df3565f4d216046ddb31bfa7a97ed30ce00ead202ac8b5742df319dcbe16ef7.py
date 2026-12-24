import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_diag_kernel(x_ptr, out_ptr, n, col_stride, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    for tile in range(0, tl.cdiv(n, BLOCK), num_progs):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs * (col_stride + 1), mask=mask, other=0.0)
        y = tl.log(1.0 + tl.exp(x))
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        n = x.shape[0] if x.shape[0] < x.shape[1] else x.shape[1]
        out = torch.empty(n, device=x.device, dtype=x.dtype)
        col_stride = x.shape[1]
        BLOCK = 128
        grid = (256,)
        _softplus_diag_kernel[grid](x, out, n, col_stride, BLOCK=BLOCK)
        return out
