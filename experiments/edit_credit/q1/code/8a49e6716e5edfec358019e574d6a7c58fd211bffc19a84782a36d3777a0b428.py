import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_1d_kernel(x_ptr, out_ptr, K, BLOCK_SIZE: tl.constexpr):
    # x_ptr -> [K] (row-major view of one row of the dim axis)
    # out_ptr -> [K]
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(x_ptr + offs, mask=mask)
    order = tl.argsort(x, descending=False)
    tl.store(out_ptr + offs, order)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        orig_shape = x.shape
        D = self.dim % x.dim()
        x = x.transpose(D, 0)          # move dim axis to front
        K = x.shape[0]
        n_out = x.numel() // K
        out = torch.empty_like(x, dtype=torch.int64)

        if K > 0:
            BLOCK_SIZE = triton.next_power_of_2(K)
            _argsort_1d_kernel[(n_out,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)

        out = out.contiguous()
        # x is a transposed view of out's memory layout (x = x.transpose(0, D) on out)
        x_t = out.transpose(0, D)
        return x_t.view(orig_shape[0], -1)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
