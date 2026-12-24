import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, OUT,
    B, C, H, W,
    C_IN,
    DIVISOR,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    hw_total = H * W
    n_out = B * C * hw_total

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    for _ in range(0, tl.cdiv(n_out, BLOCK_SIZE * nprog)):
        mask = offs < n_out

        # Decompose the output linear index into (b, c, hw).
        r = offs // hw_total
        hw = offs % hw_total
        c = r % C
        b = r // C

        src_c = tl.where(c < C_IN, c, 0)
        x_ptr = X + ((b * C_IN + src_c) * hw_total + hw)
        val = tl.load(x_ptr, mask=mask & (c < C_IN), other=0.0)
        val = val / DIVISOR

        # Second segment: c in [C_IN, 2*C_IN) -> tensor1[c - C_IN - 1]
        c2 = c - C_IN
        t1_idx = tl.where(c2 >= 0, c2, 0)
        t1_ptr = T1 + t1_idx
        v1 = tl.load(t1_ptr, mask=mask & (c2 >= 0) & (c2 < C_IN), other=0.0)

        # Third segment: c in [2*C_IN, C) -> tensor2[c - 2*C_IN - 1]
        c3 = c - 2 * C_IN
        t2_idx = tl.where(c3 >= 0, c3, 0)
        t2_ptr = T2 + t2_idx
        v2 = tl.load(t2_ptr, mask=mask & (c3 >= 0), other=0.0)

        out = tl.where(c < C_IN, val,
                       tl.where(c < 2 * C_IN, v1, v2))

        tl.store(OUT + offs, out, mask=mask)

        offs += BLOCK_SIZE * nprog


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C_IN, H, W = x.shape
        C = self.channels
        DIVISOR = float(self.divisor)

        out = torch.empty((B, C, H, W), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 1024
        grid = (256,)

        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, C, H, W,
            C_IN,
            DIVISOR,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
