import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _remainder_fused_kernel(
    X,        # [M]  group-norm output (contiguous)
    OUT,      # [M]  remainder(X, 2.0)
    M,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < M
    y = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    # torch.remainder(y, 2.0) == y - 2.0 * floor(y / 2.0), exact for |y| < 2**23.
    q = y - 2.0 * tl.floor(y * 0.5)
    tl.store(OUT + offs, q.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)

    def forward(self, x):
        x = self.group_norm(x)
        x = x.contiguous()
        M = x.numel()
        out = torch.empty_like(x)
        BLK = 1024
        grid = (triton.cdiv(M, BLK),)
        _remainder_fused_kernel[grid](x, out, M, BLK=BLK)
        return out
