import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, Y,
                       NROW, L, Lp,
                       BLOCK_SIZE: tl.constexpr,
                       PAD: tl.constexpr):
    pid0 = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    offs_l = tl.arange(0, BLOCK_SIZE)
    mask_l = offs_l < Lp

    y_ptrs = Y + pid0 * Lp + offs_l
    src = (offs_l - PAD)
    src_in = (src >= 0) & (src < L)
    src_c = tl.where(src_in, src, 0)

    x_ptrs = X + pid0 * L + src_c
    x = tl.load(x_ptrs, mask=(mask_l & src_in), other=0.0)
    r = tl.where(x > 0.0, x, 0.0)
    r = tl.where(src_in, r, 0.0)
    tl.store(y_ptrs, r, mask=mask_l)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        PAD = 2
        Lp = L + 2 * PAD
        NROW = B * C
        out = torch.empty((B, C, Lp), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(Lp)
        if BLOCK_SIZE < 16:
            BLOCK_SIZE = 16
        _relu_pad1d_kernel[(NROW,)](
            x, out,
            NROW, L, Lp,
            BLOCK_SIZE=BLOCK_SIZE, PAD=PAD,
        )
        return out
