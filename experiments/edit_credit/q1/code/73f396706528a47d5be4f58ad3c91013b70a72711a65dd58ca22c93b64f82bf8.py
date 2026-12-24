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

        in1 = c < C_IN
        in2 = (c >= C_IN) & (c < 2 * C_IN)
        in3 = c >= 2 * C_IN

        # Segment 1: x[b, c, hw] / divisor
        val = tl.load(X + (b * C_IN + c) * hw_total + hw,
                      mask=mask & in1, other=0.0)
        val = val / DIVISOR

        # Segment 2: tensor1[c - C_IN]
        val1 = tl.load(T1 + (c - C_IN), mask=mask & in2, other=0.0)

        # Segment 3: tensor2[c - 2*C_IN]
        val2 = tl.load(T2 + (c - 2 * C_IN), mask=mask & in3, other=0.0)

        out = tl.where(in1, val, tl.where(in2, val1, val2))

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
