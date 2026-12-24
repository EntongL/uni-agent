import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Fused elementwise op:
    #   mish   = x * softplus(x)          (softplus(x) = log(1 + exp(x)))
    #   y      = mish / 2
    #   out    = clamp(y + 0.5, 0, 1)     (F.hardsigmoid with default a=2, b=0.5)
    #
    # A fixed grid of 256 programs each loops over contiguous tiles of the
    # flattened [N] tensor, so the whole operator stays inside Triton.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE

    base = x_ptr + block_start
    obase = out_ptr + block_start

    for _ in range(0, N - block_start, BLOCK_SIZE):
        offs = tl.arange(0, BLOCK_SIZE)
        mask = (block_start + offs) < N
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

        # numerically stable softplus: x + log(1 + exp(-|x|))
        sp = tl.where(x >= 0.0, x + tl.log(tl.exp(-x) + 1.0), tl.log(tl.exp(x) + 1.0))
        mish = x * sp
        y = mish / 2.0
        h = tl.minimum(tl.maximum(y + 0.5, 0.0), 1.0)

        tl.store(obase + offs, h.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        NUM_PROGRAMS = 256
        _mish_hardsigmoid_kernel[(NUM_PROGRAMS,)](
            x, out, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
