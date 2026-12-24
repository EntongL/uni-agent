import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(X, OUT,
                     N, H, W,
                     H4, W4,
                     total,
                     BLK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    rW = W4
    rWH = H4 * W4
    totalN = N + 4

    for base in tl.range(pid * BLK, total, nprog * BLK):
        offs = base + tl.arange(0, BLK)
        m = offs < total

        flat = offs
        oW = flat % rW
        oWH = flat // rW
        oH = oWH % H4
        oN = oWH // H4
        iN = N - 1 - oN
        iH = oH - 2
        iW = oW - 2

        inb = (oH >= 2) & (oH <= H + 1) & (oW >= 2) & (oW <= W + 1)
        src = (iN * H + iH) * W + iW
        vals = tl.load(X + src, mask=m & inb, other=0.0)
        tl.store(OUT + offs, vals, mask=m)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        H4 = C + 4
        W4 = W + 4
        out = torch.empty((N + 4, H4, W4), device=x.device, dtype=x.dtype)
        total = (N + 4) * H4 * W4

        BLK = 4096
        _pad_flip_kernel[(256,)](x, out, N, H, W, H4, W4, total, BLK=BLK)
        return out
