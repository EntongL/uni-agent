import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(
    x_ptr, y_ptr,
    L, Lp,
    BLOCK_M: tl.constexpr, BLOCK_L: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)
    offs_l = tl.arange(0, BLOCK_L)

    base_l = tl.program_id(1) * BLOCK_L

    x_l = base_l - 2 + offs_l
    src_off = (offs_m[:, None] * L) + x_l[None, :]
    src_mask = (x_l[None, :] >= 0) & (x_l[None, :] < L)
    val = tl.load(x_ptr + src_off, mask=src_mask, other=0.0)
    val = tl.maximum(val, 0.0)

    dst_l = base_l + offs_l
    dst_off = (offs_m[:, None] * Lp) + dst_l[None, :]
    dst_mask = (dst_l[None, :] < Lp) & src_mask
    tl.store(y_ptr + dst_off, val, mask=dst_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        Lp = L + 4
        M = B * C
        y = torch.empty((B, C, Lp), dtype=x.dtype, device=x.device)

        BL = max(triton.next_power_of_2(Lp), 16)
        BM = 1
        _relu_pad1d_kernel[(M, Lp // BL + 1)](
            x, y, L, Lp,
            BLOCK_M=BM, BLOCK_L=BL,
        )
        return y
