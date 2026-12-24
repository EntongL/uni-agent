import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(
    x_ptr, y_ptr,
    M, L, Lp,
    BLOCK_M: tl.constexpr, BLOCK_L: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)

    src_l = offs_l - 2
    x_ok = (offs_m < M) & (src_l >= 0) & (src_l < L)
    base = offs_m.to(tl.int64) * L

    x = tl.load(x_ptr + base[:, None] + src_l[None, :], mask=x_ok[:, None], other=0.0)
    x = tl.maximum(x, 0.0)

    tl.store(y_ptr + (base[:, None] + 2) + offs_l[None, :], x,
             mask=(offs_m < M)[:, None] & (offs_l < Lp)[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        Lp = L + 4
        M = B * C
        y = torch.empty((B, C, Lp), dtype=x.dtype, device=x.device)

        BLOCK_L = 128
        BLOCK_M = 16
        if Lp > 1024:
            BLOCK_L = 256
        if M > 4096:
            BLOCK_M = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(Lp, BLOCK_L))
        _relu_pad1d_kernel[grid](
            x, y, M, L, Lp,
            BLOCK_M=BLOCK_M, BLOCK_L=BLOCK_L,
        )
        return y
