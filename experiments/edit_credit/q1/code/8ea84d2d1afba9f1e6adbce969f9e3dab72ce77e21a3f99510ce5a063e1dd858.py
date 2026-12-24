import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_isinf_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    # accumulate product in float32 to match torch.prod accumulation behavior
    acc = tl.full((BLOCK_SIZE,), 1.0, dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask)
        vals = vals.to(tl.float32)
        # where masked, keep acc unchanged (multiply by 1)
        vals = tl.where(mask, vals, 1.0)
        acc = acc * vals
    # reduce product over the block
    prod_val = tl.prod(acc, 0)
    is_inf = tl.isinf(prod_val)
    tl.store(OUT + row, is_inf)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=torch.bool)
        # choose block size power of 2 >= N but cap reasonably
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_isinf_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
