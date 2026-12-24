import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(
    X,
    Y,
    L,          # input seq length (dim 2)
    LO,         # out seq length = L + 4
    BLK: tl.constexpr,
):
    # One program per (b, c) row. X contiguous [B, C, L], Y contiguous [B, C, LO].
    pid_bc = tl.program_id(0)

    base_x = X + pid_bc * L
    base_y = Y + pid_bc * LO

    for start in range(0, LO, BLK):
        offs = start + tl.arange(0, BLK)
        mask = offs < LO
        src = offs - 2
        src_valid = (src >= 0) & (src < L) & mask
        xv = tl.load(base_x + src, mask=src_valid, other=0.0)
        r = tl.maximum(xv, 0.0)
        r = tl.where(src_valid, r, 0.0)
        tl.store(base_y + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        LO = L + 4
        y = torch.empty((B, C, LO), device=x.device, dtype=x.dtype)

        if x.numel() == 0:
            return y

        BLK = 256
        grid = (B * C,)
        _relu_pad1d_kernel[grid](x, y, L, LO, BLK=BLK)
        return y
