import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    N, C1, C2, D,
    divisor,
    BLOCK: tl.constexpr,
):
    # x: [B, N, D]
    # t1: [C1], t2: [C2]
    # out: [B, N + C1 + C2, D]
    # grid: (B * (N + C1 + C2) * ceil(D/BLOCK),)
    total_c = N + C1 + C2
    pid = tl.program_id(0)
    d_block = pid % ((D + BLOCK - 1) // BLOCK)
    row = pid // ((D + BLOCK - 1) // BLOCK)
    b = row // total_c
    c = row % total_c
    d_start = d_block * BLOCK
    d_offsets = d_start + tl.arange(0, BLOCK)
    d_mask = d_offsets < D

    if c < N:
        vals = tl.load(x_ptr + (b * N + c) * D + d_offsets, mask=d_mask, other=0.0)
        vals = vals / divisor
        tl.store(out_ptr + (b * total_c + c) * D + d_offsets, vals, mask=d_mask)
    elif c < N + C1:
        val = tl.load(t1_ptr + (c - N))
        tl.store(out_ptr + (b * total_c + c) * D + d_offsets, val, mask=d_mask)
    else:
        val = tl.load(t2_ptr + (c - N - C1))
        tl.store(out_ptr + (b * total_c + c) * D + d_offsets, val, mask=d_mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, N, H, W = x.shape
        D = H * W
        C1 = self.channels - N
        C2 = self.channels - (N + C1)
        total_c = N + C1 + C2
        x_2d = x.reshape(B, N, D)
        out = torch.empty((B, total_c, D), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        d_blocks = (D + BLOCK - 1) // BLOCK
        grid = (B * total_c * d_blocks,)
        _div_cat_kernel[grid](
            x_2d, self.tensor1, self.tensor2, out,
            N, C1, C2, D,
            self.divisor,
            BLOCK=BLOCK,
        )
        return out.reshape(B, total_c, H, W)
