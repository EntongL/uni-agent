import torch
import triton
import triton.language as tl


@triton.jit
def _log2_flat_kernel(X, Y, N, BLK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLK, N, npg * BLK):
        offs = start + tl.arange(0, BLK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.math.log2(x)
        tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLK = 4096
        grid = (256,)
        _log2_flat_kernel[grid](x, y, N, BLK=BLK)
        return y
