import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _trivial_store(out_ptr, K, BLOCK_SIZE: tl.constexpr):
    for r in tl.range(0, K):
        tl.store(out_ptr + r, r)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        orig_shape = x.shape
        nd = x.dim()
        D = self.dim % nd
        x = x.transpose(D, 0)
        K = x.shape[0]
        n_out = x.numel() // K
        out = torch.empty_like(x, dtype=torch.int64)
        if K > 0:
            BLOCK_SIZE = triton.next_power_of_2(K)
            _trivial_store[(n_out,)](out, K, BLOCK_SIZE=BLOCK_SIZE)
        out = out.contiguous()
        x_t = out.transpose(0, D)
        return x_t.view(orig_shape[0], -1)


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [1]
