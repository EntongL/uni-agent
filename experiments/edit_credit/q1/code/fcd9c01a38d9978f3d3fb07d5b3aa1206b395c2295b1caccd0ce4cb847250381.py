import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_hardshrink_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    c = tl.cumsum(x, axis=0)
    c = tl.where(tl.abs(c) > 0.5, c, 0.0)
    tl.store(out_ptr + row * N + offs, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = list(x.shape)
        ndim = x.dim()
        # cumsum along dim=2; move that dim to the end so it is contiguous
        perm = list(range(ndim))
        perm[2], perm[-1] = perm[-1], perm[2]
        inv = [0] * ndim
        for i, p in enumerate(perm):
            inv[p] = i
        x_perm = x.permute(perm).contiguous()
        N = shape[2]
        rows = 1
        for i in range(ndim - 1):
            rows *= x_perm.shape[i]
        out_perm = torch.empty_like(x_perm)
        BLOCK = triton.next_power_of_2(N)
        _cumsum_hardshrink_kernel[(rows,)](x_perm, out_perm, N, BLOCK=BLOCK)
        out = out_perm.permute(inv).contiguous()
        return out
