import torch
import torch.nn as nn
import triton
import triton.language as tl

_HIST_BINS = 10
_HIST_NTHREADS = 128


@triton.jit
def _add_histc_kernel(X, H, N, add_scalar,
                      BLOCK_SIZE: tl.constexpr, NBINS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs) + add_scalar
    b = tl.where((x >= 0.0) & (x < 1.0), x * 10.0, 10.0).to(tl.int32)
    for j in tl.static_range(NBINS):
        cnt = tl.sum(tl.where(b == j, 1, 0))
        tl.atomic_add(H + j, cnt)


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = float(add_scalar)

    def forward(self, x):
        N = x.numel()
        out = torch.zeros(_HIST_BINS, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _add_histc_kernel[grid](
            x, out, N, self.add_scalar,
            BLOCK_SIZE=BLOCK_SIZE, NBINS=_HIST_BINS,
            num_warps=4,
        )
        return out
