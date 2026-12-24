import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softplus_kernel(
    in_ptr, out_ptr,
    N,  # in_features (contiguous dim)
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = in_ptr + row * N
    x = tl.load(base + offs, mask=mask, other=0.0)
    # Exclusive running prefix over contiguous dim via scan, then inclusive cumsum.
    # Use tl.cumsum (inclusive) which gives cumsum directly.
    cs = tl.cumsum(x, 0)
    # Softplus: log(1 + exp(x)), stable form
    sp = tl.log(1.0 + tl.exp(cs))
    obase = out_ptr + row * N
    tl.store(obase + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _cumsum_softplus_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
