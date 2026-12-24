import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # One program per row; x is (rows, N) contiguous and softmax runs over the
    # last (N) axis. Computes cos(softmax(row)) in fp32, stores fp32.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    p = e / s
    tl.store(out_ptr + row * N + offs, tl.cos(p), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # Move the softmax axis to the last position so a simple row kernel can
        # reduce over it, then restore the original layout.
        ndim = x.dim()
        if self.dim == ndim - 1:
            xp = x
        else:
            xp = x.movedim(self.dim, -1)
        N = xp.shape[-1]
        rows = xp.numel() // N
        outp = torch.empty_like(xp)
        BLOCK = triton.next_power_of_2(N)
        _softmax_cos_kernel[(rows,)](xp, outp, N, BLOCK_SIZE=BLOCK)
        if self.dim == ndim - 1:
            return outp
        return outp.movedim(-1, self.dim)
